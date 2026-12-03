"""Analysis of a finished run (PRD 7.9, 7.10): the tables the report draws on.

    from src import analysis
    paths = analysis.run(df, out_dir, profile)    # main.py calls this after the runs

Reads only what experiment.run_all saved in out_dir (metrics, predictions,
reference policies), plus the cleaned data for each test prompt's outcomes,
and writes to out_dir/analysis/:

    features_vs_models.csv          setting x router x feature set: lift mean, std and range,
                                    seed std, share of the ceiling, within-benchmark lift,
                                    Cost@95%, cost and quality at the validation threshold
    features_vs_models_summary.csv  per setting: range of router means vs range of
                                    feature-set means vs typical seed std (PRD 7.9)
    reference_points.csv            per test split: random routing and a perfect classifier
    per_benchmark.csv               random split: each benchmark's lift and share sent to
                                    strong, per router x feature set (MBPP is its own row)
    lobo_by_benchmark.csv           each held-out benchmark, per router x feature set
    hard_queries.csv                random split: share sent to strong at the threshold, by
                                    what the two models got right (incl. strong wrong)
    importance_handbuilt.csv        permutation importance of the 13 hand-built features
    analysis.md                     the tables in Markdown, numbers only

Nothing here chooses anything on test. The one model it refits (for
permutation importance) is the tree router picked by validation AUC, with
the settings validation chose, and it's scored on validation (PRD Dec 2).
The benchmark label is used only to group results, never as a score
(PRD 0.4).
"""

import json

import numpy as np
import pandas as pd

import config
from src import data, experiment, metrics, routers, splits, summary

ANALYSIS_DIR = "analysis"
TREE_ROUTERS = ["hgb", "rf"]     # candidates for the importance analysis (PRD Dec 2)

# What the two models got right on a prompt. Only "only_strong_right" gains
# quality when sent to strong; the two "strong wrong" kinds are the hard
# queries (PRD 7.9): sending them to strong costs more and gains nothing, or
# loses quality.
OUTCOMES = {
    (0, 1): "only_strong_right",
    (1, 1): "both_right",
    (0, 0): "both_wrong",
    (1, 0): "only_cheap_right",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _ordered(frame, cols=("setting", "router", "feature_set")):
    """Rows in the report's order: random before lobo, routers in registry
    order, feature sets in config order (anything unknown goes last)."""
    order = {"setting": config.SETTINGS, "router": list(routers.ROUTERS),
             "feature_set": config.FEATURE_SETS}
    keys = []
    for c in cols:
        if c in frame and c in order:
            rank = {v: i for i, v in enumerate(order[c])}
            frame = frame.assign(**{f"_{c}": frame[c].map(lambda v: rank.get(v, len(rank)))})
            keys.append(f"_{c}")
    if not keys:
        return frame.reset_index(drop=True)
    return frame.sort_values(keys, kind="stable").drop(columns=keys).reset_index(drop=True)


def _lift(scores, q_cheap, q_strong, c_cheap, c_strong):
    """Curve AUC minus random routing's AUC; NaN where routing is undefined
    (both models cost the same on every prompt of a small group)."""
    try:
        curve = metrics.routing_curve(scores, q_cheap, q_strong, c_cheap, c_strong)
    except ValueError:
        return np.nan
    return metrics.curve_auc(curve) - metrics.random_auc(np.mean(q_cheap), np.mean(q_strong))


def _std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else np.nan


def _predictions(out_dir, row, by_id):
    """One cell's saved test predictions, joined with each prompt's outcomes."""
    name = experiment.cell_name(row["setting"], row["heldout"], int(row["seed"]),
                                row["feature_set"], row["router"])
    pred = pd.read_csv(out_dir / "predictions" / f"{name}.csv.gz")
    part = by_id.loc[pred["sample_id"], ["q_cheap", "q_strong", "c_cheap", "c_strong", "y"]]
    pred = pd.concat([pred.reset_index(drop=True), part.reset_index(drop=True)], axis=1)
    if len(pred) != int(row["n_test"]):
        raise ValueError(f"{name}: {len(pred)} predictions but n_test = {row['n_test']}")
    return pred


def _arrays(part):
    return (part["q_cheap"].to_numpy(), part["q_strong"].to_numpy(),
            part["c_cheap"].to_numpy(), part["c_strong"].to_numpy())


# --------------------------------------------------------------------------
# Reference points
# --------------------------------------------------------------------------
def random_cost95_pct(q_cheap_mean, q_strong_mean, c_cheap_mean, c_strong_mean,
                      target=config.TARGET_QUALITY_FRAC):
    """Expected cost of random routing at 95% of always-strong quality, as a
    percentage of always-strong cost.

    Sending a random share p to strong gives expected quality
    qc + p (qs - qc) and cost cc + p (cs - cc), both straight lines in p,
    so the cheapest p that reaches the target is
    p = (target qs - qc) / (qs - qc), clipped to [0, 1]. (Cost@95% for a
    router reads only the thresholds it can actually use; random routing can
    hit any share by coin flips, so its expected line is the fair comparison.)
    """
    gap = q_strong_mean - q_cheap_mean
    p = 1.0 if gap <= 0 else float(np.clip((target * q_strong_mean - q_cheap_mean) / gap, 0, 1))
    return 100.0 * (c_cheap_mean + p * (c_strong_mean - c_cheap_mean)) / c_strong_mean


def reference_points(test_parts):
    """Per test split: random routing and a perfect classifier of y.

    The routers are trained to predict y (the cheap model is right), so a
    router that knew y exactly is the natural ceiling for them: it sends
    every cheap-wrong prompt to strong first. test_parts maps
    (setting, heldout, seed) to that split's test outcomes.
    """
    rows = []
    for (setting, heldout, seed), part in test_parts.items():
        qc, qs, cc, cs = _arrays(part)
        curve = metrics.routing_curve(part["y"].to_numpy(dtype=float), qc, qs, cc, cs)
        rand_auc = metrics.random_auc(qc.mean(), qs.mean())
        rows.append({
            "setting": setting, "heldout": heldout, "seed": seed, "n_test": len(part),
            "q_cheap": qc.mean(), "q_strong": qs.mean(), "random_auc": rand_auc,
            "random_cost95_pct": random_cost95_pct(qc.mean(), qs.mean(), cc.mean(), cs.mean()),
            "perfect_lift": metrics.curve_auc(curve) - rand_auc,
            "perfect_cost95_pct": metrics.cost_at_95_test(curve, qs.mean(), cs.mean()),
        })
    return _ordered(pd.DataFrame(rows), ("setting",))


# --------------------------------------------------------------------------
# Per benchmark and hard queries (random split, from the saved predictions)
# --------------------------------------------------------------------------
def per_benchmark_runs(preds):
    """One row per random-split run x benchmark (plus "ALL", the whole test set).

    within_lift orders each benchmark's prompts by the router's scores and
    compares with random routing inside that benchmark, so it shows whether
    the router ranks prompts of the same kind, not just tells kinds apart.
    For ALL it equals the run's lift.
    """
    rows = []
    for key, pred in preds.items():
        router, fs, seed = key
        for group, part in [("ALL", pred), *pred.groupby("group", sort=True)]:
            to_strong = part["to_strong"].to_numpy(dtype=bool)
            qc, qs, cc, cs = _arrays(part)
            rows.append({
                "router": router, "feature_set": fs, "seed": seed, "group": group,
                "n_test": len(part), "cheap_acc": qc.mean(), "strong_acc": qs.mean(),
                "within_lift": _lift(part["score"].to_numpy(), qc, qs, cc, cs),
                "share_to_strong_at_t": to_strong.mean(),
                "quality_at_t": np.where(to_strong, qs, qc).mean(),
            })
    return pd.DataFrame(rows)


def per_benchmark(runs):
    """per_benchmark_runs averaged over seeds (mean, and std where there are
    several seeds)."""
    g = runs.groupby(["router", "feature_set", "group"], sort=False)
    out = g.agg(n_runs=("seed", "size"), n_test_mean=("n_test", "mean"),
                cheap_acc=("cheap_acc", "mean"), strong_acc=("strong_acc", "mean"),
                within_lift_mean=("within_lift", "mean"),
                within_lift_std=("within_lift", _std),
                share_to_strong_at_t_mean=("share_to_strong_at_t", "mean"),
                share_to_strong_at_t_std=("share_to_strong_at_t", _std),
                quality_at_t_mean=("quality_at_t", "mean")).reset_index()
    # ALL first, then benchmarks by size, so the big ones lead.
    size = runs[runs["group"] != "ALL"].groupby("group")["n_test"].mean()
    out["_g"] = out["group"].map(lambda g: -np.inf if g == "ALL" else -size[g])
    return _ordered(out.sort_values("_g", kind="stable").drop(columns="_g"),
                    ("router", "feature_set"))


def weighted_within_lift(runs):
    """Within-benchmark lift per run, averaged over benchmarks weighted by
    their test size, then over seeds: one number per router x feature set.
    Weighting by size keeps a 30-prompt benchmark from counting as much as
    MMLU; per_benchmark.csv has the unweighted per-benchmark values."""
    b = runs[(runs["group"] != "ALL") & runs["within_lift"].notna()]
    per_run = b.groupby(["router", "feature_set", "seed"]).apply(
        lambda g: np.average(g["within_lift"], weights=g["n_test"]), include_groups=False)
    return per_run.groupby(["router", "feature_set"]).mean().rename("within_lift_weighted")


def hard_queries(preds):
    """Share sent to strong at the validation threshold, by outcome kind.

    One row per router x feature set x outcome (plus "all"), mean over seeds.
    A useful router sends "only_strong_right" prompts to strong far more
    often than the others; sending "both_wrong" ones costs money for no
    gain, and "only_cheap_right" ones lose quality.
    """
    rows = []
    for (router, fs, seed), pred in preds.items():
        kind = [OUTCOMES[(int(a), int(b))] for a, b in zip(pred["q_cheap"], pred["q_strong"])]
        pred = pred.assign(outcome=kind)
        for outcome, part in [("all", pred), *pred.groupby("outcome")]:
            rows.append({"router": router, "feature_set": fs, "seed": seed, "outcome": outcome,
                         "share_of_test": len(part) / len(pred),
                         "share_to_strong_at_t": part["to_strong"].astype(bool).mean()})
    runs = pd.DataFrame(rows)
    out = runs.groupby(["router", "feature_set", "outcome"], sort=False).agg(
        n_runs=("seed", "size"), share_of_test=("share_of_test", "mean"),
        share_to_strong_at_t_mean=("share_to_strong_at_t", "mean"),
        share_to_strong_at_t_std=("share_to_strong_at_t", _std)).reset_index()
    rank = {k: i for i, k in enumerate(["all", *OUTCOMES.values()])}
    out = out.sort_values("outcome", key=lambda s: s.map(rank), kind="stable")
    return _ordered(out, ("router", "feature_set"))


# --------------------------------------------------------------------------
# Features vs models (PRD 7.9)
# --------------------------------------------------------------------------
def features_vs_models(m, refs_points=None, within=None):
    """One row per setting x router x feature set.

    seed_std is the spread from redrawing the split with another seed: the
    std over seeds for the random split, and for leave-one-benchmark-out the
    std over seeds within each held-out benchmark, then the median over
    benchmarks (benchmarks differ far more than seeds, so pooling them would
    overstate seed noise). lift_std is over every run in the cell.
    """
    m = m.assign(quality_frac_at_t=m["quality_at_t"] / m["q_always_strong"],
                 met=m["met_target_at_t"].astype(str).str.lower().isin(["true", "1"]))
    if refs_points is not None and len(refs_points):
        key = ["setting", "heldout", "seed"]
        m = m.merge(refs_points[key + ["perfect_lift"]], on=key, how="left")
        m["share_of_ceiling"] = m["lift"] / m["perfect_lift"]
    rows = []
    for (setting, router, fs), g in m.groupby(["setting", "router", "feature_set"], sort=False):
        row = {
            "setting": setting, "router": router, "feature_set": fs, "n_runs": len(g),
            "lift_mean": g["lift"].mean(), "lift_std": _std(g["lift"]),
            "lift_min": g["lift"].min(), "lift_max": g["lift"].max(),
            "seed_std": g.groupby("heldout")["lift"].agg(_std).median(),
            "test_auc_mean": g["test_auc"].mean(), "roc_auc_mean": g["roc_auc"].mean(),
            "cost95_test_pct_mean": g["cost95_test_pct"].mean(),
            "cost_pct_at_t_mean": g["cost_pct_at_t"].mean(),
            "quality_frac_at_t_mean": g["quality_frac_at_t"].mean(),
            "quality_frac_at_t_min": g["quality_frac_at_t"].min(),
            "met_at_t": int(g["met"].sum()),
        }
        if "share_of_ceiling" in g:
            row["share_of_ceiling_mean"] = g["share_of_ceiling"].mean()
        rows.append(row)
    out = pd.DataFrame(rows)
    if within is not None and len(within):
        w = within.reset_index().assign(setting="random")
        out = out.merge(w, on=["setting", "router", "feature_set"], how="left")
    return _ordered(out)


def features_vs_models_summary(fvm):
    """Per setting: does the router or the feature set move lift more, and is
    either bigger than seed noise? (PRD 7.9; the team decides the wording.)"""
    rows = []
    for setting, g in fvm.groupby("setting", sort=False):
        by_router = g.groupby("router")["lift_mean"].mean()
        by_fs = g.groupby("feature_set")["lift_mean"].mean()
        best, worst = g.loc[g["lift_mean"].idxmax()], g.loc[g["lift_mean"].idxmin()]
        rows.append({
            "setting": setting, "n_cells": len(g),
            "router_means_range": by_router.max() - by_router.min(),
            "best_router": by_router.idxmax(), "worst_router": by_router.idxmin(),
            "feature_set_means_range": by_fs.max() - by_fs.min(),
            "best_feature_set": by_fs.idxmax(), "worst_feature_set": by_fs.idxmin(),
            "typical_seed_std": g["seed_std"].median(),
            "best_cell": f"{best['router']} / {best['feature_set']}",
            "best_cell_lift": best["lift_mean"],
            "worst_cell": f"{worst['router']} / {worst['feature_set']}",
            "worst_cell_lift": worst["lift_mean"],
        })
    return _ordered(pd.DataFrame(rows), ("setting",))


def lobo_by_benchmark(lobo):
    """Each held-out benchmark x router x feature set, over seeds."""
    lobo = lobo.assign(quality_frac_at_t=lobo["quality_at_t"] / lobo["q_always_strong"],
                       met=lobo["met_target_at_t"].astype(str).str.lower().isin(["true", "1"]))
    out = lobo.groupby(["heldout", "router", "feature_set"], sort=False).agg(
        n_runs=("seed", "size"), n_test=("n_test", "first"),
        lift_mean=("lift", "mean"), lift_std=("lift", _std),
        lift_min=("lift", "min"), lift_max=("lift", "max"),
        cost_pct_at_t_mean=("cost_pct_at_t", "mean"),
        quality_frac_at_t_mean=("quality_frac_at_t", "mean"),
        met_at_t=("met", "sum")).reset_index()
    return _ordered(out, ("router", "feature_set"))


# --------------------------------------------------------------------------
# Permutation importance (PRD Dec 2)
# --------------------------------------------------------------------------
def importance_handbuilt(df, rnd, profile, log=print):
    """Permutation importance of the hand-built features, on validation.

    The tree router is the one with the higher mean validation AUC on the
    hand-built features over the random-split seeds (never test). For each
    seed it's refit on that seed's training rows with the settings
    validation chose, and each feature column of the validation set is
    shuffled config.IMPORTANCE_REPEATS times; importance = the drop in
    validation curve AUC. val_auc_refit should equal the saved val_auc,
    which checks the refit is the same model the run selected.
    """
    hb = rnd[(rnd["feature_set"] == "handbuilt") & rnd["router"].isin(TREE_ROUTERS)]
    if hb.empty:
        return pd.DataFrame()
    best = hb.groupby("router")["val_auc"].mean().idxmax()
    log(f"Permutation importance: {best} on the hand-built features "
        f"(higher mean validation AUC of {', '.join(sorted(hb['router'].unique()))}).")
    rows = []
    for row in hb[hb["router"] == best].sort_values("seed").itertuples():
        seed = int(row.seed)
        split = splits.random_split(df, seed)
        X_train, X_val, _ = experiment.fit_features(df, split, "handbuilt", profile, seed)
        train, val = df.iloc[split["train"]], df.iloc[split["val"]]
        model = routers.make(best, seed, **json.loads(row.best_params))
        model.fit(X_train, train["y"].to_numpy())
        val_out = experiment.outcome_arrays(val)

        def auc(X):
            return metrics.curve_auc(metrics.routing_curve(model.score(X), *val_out))

        base = auc(X_val)
        rng = np.random.default_rng(seed)
        for j, name in enumerate(config.HANDBUILT_FEATURES):
            drops = []
            for _ in range(config.IMPORTANCE_REPEATS):
                X_perm = X_val.copy()
                X_perm[:, j] = rng.permutation(X_perm[:, j])
                drops.append(base - auc(X_perm))
            rows.append({"router": best, "seed": seed, "feature": name,
                         "importance_mean": float(np.mean(drops)), "importance_std": _std(drops),
                         "val_auc_refit": base, "val_auc_run": row.val_auc})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------
def _num(v, spec):
    return "n/a" if pd.isna(v) else format(v, spec)


def _md_table(frame, columns):
    """columns: list of (header, column name or callable(row), format spec)."""
    lines = ["| " + " | ".join(h for h, _, _ in columns) + " |", "|---" * len(columns) + "|"]
    for _, r in frame.iterrows():
        cells = []
        for _, col, spec in columns:
            v = col(r) if callable(col) else r[col]
            cells.append(_num(v, spec) if spec else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _pm(r, mean, std, spec):
    text = _num(r[mean], spec)
    return text if pd.isna(r[std]) else f"{text} ± {_num(r[std], spec.lstrip('+'))}"


def markdown(profile, fvm, fvm_sum, refs_points, bench, lobo_b, hard, imp):
    name = profile["name"].upper()
    lines = [f"# {name} run: analysis tables", "",
             "Generated by `src/analysis.py` from the metrics, predictions and reference "
             "policies in this run's folder; each table names its CSV in `analysis/`. "
             "Lift = test curve AUC minus random routing's AUC. ± is the std over runs.", ""]
    if profile["name"] == "sample":
        lines += ["**Not the report's results**: the bundled sample with the SAMPLE grids.", ""]

    for setting, label in [("random", "Random split"), ("lobo", "Leave-one-benchmark-out")]:
        f = fvm[fvm["setting"] == setting]
        if f.empty:
            continue
        cols = [("Router", "router", None), ("Features", "feature_set", None),
                ("Runs", "n_runs", "d"),
                ("Lift", lambda r: _pm(r, "lift_mean", "lift_std", "+.4f"), None),
                ("Seed std", "seed_std", ".4f"),
                ("Cost@95% test curve", "cost95_test_pct_mean", ".1f"),
                ("Cost at t*", "cost_pct_at_t_mean", ".1f"),
                ("Quality at t* / strong", "quality_frac_at_t_mean", ".3f"),
                ("Met 95% at t*", lambda r: f"{int(r['met_at_t'])}/{int(r['n_runs'])}", None)]
        # Held out, both the router's lift and the ceiling's are small and flip
        # sign between benchmarks, so their ratio says little; the CSV keeps it.
        if "share_of_ceiling_mean" in f and setting == "random":
            cols.insert(5, ("Share of ceiling", "share_of_ceiling_mean", ".3f"))
        if "within_lift_weighted" in f and f["within_lift_weighted"].notna().any():
            cols.insert(5, ("Within-benchmark lift (size-weighted)", "within_lift_weighted", "+.4f"))
        lines += [f"## Features vs models: {label} (`features_vs_models.csv`)", "",
                  *_md_table(f, cols), ""]
        s = fvm_sum[fvm_sum["setting"] == setting]
        if len(s):
            s = s.iloc[0]
            lines += [f"Range of router means {_num(s['router_means_range'], '.4f')} "
                      f"({s['worst_router']} to {s['best_router']}); range of feature-set means "
                      f"{_num(s['feature_set_means_range'], '.4f')} ({s['worst_feature_set']} to "
                      f"{s['best_feature_set']}); typical seed std "
                      f"{_num(s['typical_seed_std'], '.4f')} (`features_vs_models_summary.csv`).",
                      ""]

    r = refs_points[refs_points["setting"] == "random"]
    if len(r):
        lines += ["## Reference points, random split (`reference_points.csv`)", "",
                  f"Mean over {len(r)} test split{'s' if len(r) != 1 else ''}: random routing "
                  f"reaches 95% of always-strong quality at "
                  f"{_num(r['random_cost95_pct'].mean(), '.1f')}% of its cost. A perfect "
                  f"classifier of y (cheap model right) has lift "
                  f"{_num(r['perfect_lift'].mean(), '+.4f')} and Cost@95% "
                  f"{_num(r['perfect_cost95_pct'].mean(), '.1f')}%.", ""]

    if len(bench):
        b = bench.groupby("group", sort=False).agg(
            n=("n_test_mean", "mean"), cheap=("cheap_acc", "mean"), strong=("strong_acc", "mean"),
            lift=("within_lift_mean", "mean"), lift_min=("within_lift_mean", "min"),
            lift_max=("within_lift_mean", "max"),
            share=("share_to_strong_at_t_mean", "mean")).reset_index()
        lines += ["## Per benchmark, random split (`per_benchmark.csv`)", "",
                  "Mean over routers, feature sets and seeds; min and max are over the "
                  "router x feature-set cells. GSM8K isn't in the data: rule D1 dropped it "
                  "(its scores aren't 0/1), so MBPP is the only free-form benchmark.", "",
                  *_md_table(b, [("Benchmark", "group", None), ("Test prompts", "n", ".0f"),
                                 ("Cheap acc", "cheap", ".3f"), ("Strong acc", "strong", ".3f"),
                                 ("Within lift", "lift", "+.4f"),
                                 ("Min", "lift_min", "+.4f"), ("Max", "lift_max", "+.4f"),
                                 ("Share to strong at t*", "share", ".3f")]), ""]

    if len(lobo_b):
        lb = lobo_b.groupby("heldout", sort=False).agg(
            n=("n_test", "first"), lift=("lift_mean", "mean"), lift_min=("lift_min", "min"),
            lift_max=("lift_max", "max"), cost=("cost_pct_at_t_mean", "mean"),
            met=("met_at_t", "sum"), runs=("n_runs", "sum")).reset_index()
        lines += ["## Held-out benchmarks (`lobo_by_benchmark.csv`)", "",
                  "Mean over routers, feature sets and seeds; min and max are over all runs.", "",
                  *_md_table(lb, [("Held out", "heldout", None), ("Test prompts", "n", "d"),
                                  ("Lift", "lift", "+.4f"), ("Min", "lift_min", "+.4f"),
                                  ("Max", "lift_max", "+.4f"), ("Cost at t*", "cost", ".1f"),
                                  ("Met 95% at t*",
                                   lambda r: f"{int(r['met'])}/{int(r['runs'])}", None)]), ""]

    if len(hard):
        h = hard.groupby("outcome", sort=False).agg(
            share=("share_of_test", "mean"), to_strong=("share_to_strong_at_t_mean", "mean"),
            lo=("share_to_strong_at_t_mean", "min"),
            hi=("share_to_strong_at_t_mean", "max")).reset_index()
        lines += ["## Hard queries, random split (`hard_queries.csv`)", "",
                  "Share of test prompts of each kind sent to strong at the validation "
                  "threshold. Mean over routers, feature sets and seeds; min and max are over "
                  "the router x feature-set cells.", "",
                  *_md_table(h, [("Outcome", "outcome", None), ("Share of test", "share", ".3f"),
                                 ("Sent to strong", "to_strong", ".3f"),
                                 ("Min", "lo", ".3f"), ("Max", "hi", ".3f")]), ""]

    if len(imp):
        i = imp.groupby("feature", sort=False).agg(
            mean=("importance_mean", "mean"), std=("importance_mean", _std),
            seeds=("seed", "size")).reset_index().sort_values("mean", ascending=False)
        lines += ["## Permutation importance, hand-built features (`importance_handbuilt.csv`)",
                  "",
                  f"Router `{imp['router'].iloc[0]}` (higher mean validation AUC of the tree "
                  f"routers), refit per seed with the settings validation chose. Importance = "
                  f"drop in validation curve AUC when the feature is shuffled "
                  f"({config.IMPORTANCE_REPEATS} shuffles); ± is the std over seeds.", "",
                  *_md_table(i, [("Feature", "feature", None),
                                 ("Importance", lambda r: _pm(r, "mean", "std", "+.5f"), None),
                                 ("Seeds", "seeds", "d")]), ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def run(df, out_dir, profile, write_dir=None, log=print):
    """Compute every table from the run saved in out_dir; write them to
    write_dir (default out_dir/analysis) and return the paths written."""
    rnd, lobo, _ = summary.load(out_dir)
    write_dir = write_dir or out_dir / ANALYSIS_DIR
    write_dir.mkdir(parents=True, exist_ok=True)
    parts = [x for x in (rnd, lobo) if len(x)]
    if not parts:
        log(f"Analysis skipped: no metrics in {out_dir}")
        return []
    m = pd.concat(parts, ignore_index=True)
    by_id = df.set_index(data.ID_COL)
    if not by_id.index.is_unique:
        raise ValueError("sample ids aren't unique; predictions can't be matched to prompts")

    # Test outcomes of every split, read from one saved prediction file per
    # split, so the reference points use exactly the run's test sets.
    test_parts = {}
    for key, rows in m.groupby(["setting", "heldout", "seed"], sort=False):
        test_parts[key] = _predictions(out_dir, rows.iloc[0], by_id)
    refs_points = reference_points(test_parts)

    preds = {(r["router"], r["feature_set"], int(r["seed"])): _predictions(out_dir, r, by_id)
             for _, r in rnd.iterrows()}
    bench_runs = per_benchmark_runs(preds) if preds else pd.DataFrame()
    bench = per_benchmark(bench_runs) if preds else pd.DataFrame()
    within = weighted_within_lift(bench_runs) if preds else None
    hard = hard_queries(preds) if preds else pd.DataFrame()
    fvm = features_vs_models(m, refs_points, within)
    fvm_sum = features_vs_models_summary(fvm)
    lobo_b = lobo_by_benchmark(lobo) if len(lobo) else pd.DataFrame()
    imp = importance_handbuilt(df, rnd, profile, log) if len(rnd) else pd.DataFrame()

    tables = {"features_vs_models.csv": fvm, "features_vs_models_summary.csv": fvm_sum,
              "reference_points.csv": refs_points, "per_benchmark.csv": bench,
              "lobo_by_benchmark.csv": lobo_b, "hard_queries.csv": hard,
              "importance_handbuilt.csv": imp}
    paths = []
    for name, table in tables.items():
        if len(table):
            table.to_csv(write_dir / name, index=False)
            paths.append(write_dir / name)
    md = write_dir / "analysis.md"
    md.write_text(markdown(profile, fvm, fvm_sum, refs_points, bench, lobo_b, hard, imp))
    paths.append(md)
    return paths
