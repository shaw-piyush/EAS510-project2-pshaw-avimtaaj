"""Report tables and figures from the full results (PRD 10, Dec 2 to Dec 3).

    python scripts/report_tables.py

Reads only files that real runs saved under results/full/, and writes:

    results/full/report_tables.md
        Table 1  LR baseline vs every router, random split (test AUC, lift,
                 paired difference from LR), per feature set
        Table 2  the same for leave-one-benchmark-out
        Table 3  cost at the validation-chosen threshold, random split
        Table 4  reference policies, random split
        Table 5  multi-model routing: policies, lambda = 0, the lambda chosen
                 on validation, and two points read off the test curve
                 (labelled optimistic)
        Table 6  multi-model classifiers: Brier score vs a constant guess
        Figure list with alt text
    results/full/figures/quality_cost_random_<features>_seed0.png
        (Piyush's summary.draw_figures, unchanged)
    results/full/figures/lobo_lift_<features>.png

Why a separate script instead of src/summary.py: summary.py is Piyush's and
writes the short summary.md that `python main.py` (and `--full`) prints; the
report needs more (both settings, paired differences from the baseline, the
multi-model tables), and his file isn't Avimta's to change.

Why report_tables.md and not summary.md: `python main.py --full` writes
results/full/summary.md, so sharing that name would make each script
overwrite the other's output. The quality_cost_random_* figures are drawn by
the same summary.draw_figures call in both, so they come out identical and
sharing them is harmless.

Conventions, so every cell means the same thing:
- "mean ± std" is over the 5 seeds (std with ddof=1). A seed is the unit
  because each seed is a separate split and hyperparameter search.
- "Δ vs LR" is the mean over seeds of (router - LR) on the SAME seed and
  feature set. Pairing by seed removes the split-to-split noise both share,
  so it is a fairer comparison than subtracting two means.
- LOBO (team decision, Dec 6, same as analysis.md): "mean ± std" is over
  all 35 runs (7 held-out benchmarks x 5 seeds), each benchmark counting
  equally whatever its size. The test set there is the whole held-out
  benchmark, so a seed only changes the train/validation split; the std
  over seeds alone is tiny and would make router differences look more
  certain than they are. The 35-run std shows how much the result moves
  from one unseen benchmark to another. Δ pairs each run with LR's run on
  the same seed and held-out benchmark.
Offline; no model is fit here.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import plots, routers, summary  # noqa: E402

OUT = config.FULL["results_dir"]
MM = OUT / "multimodel"
BASELINE = "lr"


def fmt(values, spec=".4f"):
    v = pd.Series(values, dtype=float).dropna()
    if v.empty:
        return "n/a"
    text = format(v.mean(), spec)
    return text + (" ± " + format(v.std(ddof=1), spec.lstrip("+")) if len(v) > 1 else "")


def ordered(present, order):
    return [x for x in order if x in set(present)] + sorted(set(present) - set(order))


def per_run(metrics, col, by_benchmark=False):
    """One value per run: (router, feature_set, seed) on the random split;
    (router, feature_set, seed, heldout) for LOBO, i.e. 35 runs per cell."""
    keys = ["router", "feature_set", "seed"] + (["heldout"] if by_benchmark else [])
    return metrics.groupby(keys)[col].mean()


def baseline_table(metrics, col, label, by_benchmark=False):
    """Rows: routers (LR first, marked baseline). Cells: mean ± std over
    runs, and the run-paired difference from LR for every other router."""
    s = per_run(metrics, col, by_benchmark)
    names = ordered(metrics["router"], list(routers.ROUTERS))
    feats = ordered(metrics["feature_set"], config.FEATURE_SETS)
    lines = [f"| Router | " + " | ".join(feats) + " |", "|---" * (len(feats) + 1) + "|"]
    for r in names:
        cells = []
        for fs in feats:
            v = s.loc[(r, fs)]
            cell = fmt(v, "+.4f" if col == "lift" else ".4f")
            if r != BASELINE:
                d = (v - s.loc[(BASELINE, fs)]).dropna()
                cell += f" (Δ {d.mean():+.4f})"
            cells.append(cell)
        tag = f"{r} (baseline)" if r == BASELINE else r
        lines.append(f"| {tag} | " + " | ".join(cells) + " |")
    return [f"**{label}**", "", *lines]


def best_by_validation(rnd):
    """Router and feature set with the highest mean VALIDATION AUC (never test)."""
    m = rnd.groupby(["router", "feature_set"])["val_auc"].mean()
    return m.idxmax(), m.max()


def cost_table(rnd):
    names = ordered(rnd["router"], list(routers.ROUTERS))
    feats = ordered(rnd["feature_set"], config.FEATURE_SETS)
    lines = ["| Router | " + " | ".join(feats) + " |", "|---" * (len(feats) + 1) + "|"]
    for r in names:
        cells = []
        for fs in feats:
            sel = rnd[(rnd["router"] == r) & (rnd["feature_set"] == fs)]
            met = int(sel["met_target_at_t"].astype(str).str.lower().eq("true").sum())
            cells.append(f"{fmt(sel['cost_pct_at_t'], '.1f')} (met {met}/{len(sel)})")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return lines


def policy_table(refs):
    refs = refs[refs["setting"] == "random"].copy()
    strong = refs[refs["policy"] == "always_strong"].set_index("seed")["cost"]
    refs["cost_pct"] = 100 * refs["cost"] / refs["seed"].map(strong)
    lines = ["| Policy | Quality | Cost (% of always-strong) |", "|---|---|---|"]
    for p in ["always_cheap", "always_strong", "random", "oracle"]:
        sel = refs[refs["policy"] == p]
        lines.append(f"| {p.replace('_', '-')} | {fmt(sel['quality'])} | {fmt(sel['cost_pct'], '.1f')} |")
    return lines


def multimodel_tables(suffix):
    pol = pd.read_csv(MM / f"policies_{suffix}.csv")
    brier = pd.read_csv(MM / f"brier_{suffix}.csv")
    names = ordered(pol["router"], list(routers.ROUTERS))
    # Reference policies are the same for every router (same splits, same
    # candidates), so show them once, from the first router's rows.
    ref = pol[pol["router"] == names[0]]
    lines = ["| Policy | Quality | Cost (% of always-strongest) |", "|---|---|---|"]
    for p in ["always_cheapest", "always_strongest", "oracle"]:
        sel = ref[ref["policy"] == p]
        lines.append(f"| {p.replace('_', '-')} | {fmt(sel['quality'])} | {fmt(sel['cost_pct'], '.2f')} |")
    # Two fair operating points: λ = 0 (fixed in advance) and the λ chosen on
    # VALIDATION by multimodel.choose_lambda (selected_<suffix>.csv). The
    # multi-model runs were redone after the freeze (557f64e) only to add that
    # validation choice; no earlier column changed. The other two rows are
    # READ OFF THE TEST CURVE (Piyush's review of PR #12): they pick λ by
    # looking at test results, so they are optimistic upper bounds, like the
    # two-model Cost@95% read off the test curve, not points we would choose.
    sel_path = MM / f"selected_{suffix}.csv"
    if not sel_path.exists():
        sys.exit(f"{sel_path} missing: rerun src.multimodel with the validation-λ code first")
    chosen = pd.read_csv(sel_path)
    for r in names:
        q0, c0, best_q, match = [], [], [], []
        for seed in sorted(pol["seed"].unique()):
            c = pd.read_csv(MM / "curves" / f"tfidf_{r}_seed{seed}.csv")
            strong_q = pol[(pol["router"] == r) & (pol["seed"] == seed)
                           & (pol["policy"] == "always_strongest")]["quality"].item()
            q0.append(c.loc[c["lambda"] == 0, "quality"].item())
            c0.append(c.loc[c["lambda"] == 0, "cost_pct"].item())
            best_q.append(c["quality"].max())
            ok = c[c["quality"] >= strong_q]
            if len(ok):  # seeds where no λ reaches always-strongest are left out
                match.append(ok["cost_pct"].min())
        n = len(q0)
        lines.append(f"| {r} router, λ = 0 | {fmt(q0)} | {fmt(c0, '.2f')} |")
        # When no λ reaches the target on validation, choose_lambda falls back
        # to λ = 0, so the val_met count must be shown next to the result.
        s = chosen[chosen["router"] == r].sort_values("seed")
        val_met = int(s["val_met"].astype(str).str.lower().eq("true").sum())
        test_met = int(s["test_met"].astype(str).str.lower().eq("true").sum())
        lams = ", ".join(format(x, "g") for x in s["lambda"])
        lines.append(f"| {r} router, λ chosen on validation (cheapest λ reaching always-strongest "
                     f"quality on validation; λ by seed: {lams}; target met on validation "
                     f"{val_met}/{len(s)}, on test {test_met}/{len(s)}) | {fmt(s['quality'])} | "
                     f"{fmt(s['cost_pct'], '.2f')} |")
        lines.append(f"| {r} router, highest test quality over the λ sweep (read off the test "
                     f"curve, optimistic) | {fmt(best_q)} | n/a |")
        lines.append(f"| {r} router, cheapest λ reaching always-strongest quality (read off the "
                     f"test curve, optimistic; mean over the {len(match)}/{n} seeds where some λ "
                     f"reaches it) | ≥ always-strongest | {fmt(match, '.2f')} |")

    b = brier.groupby(["router", "model"]).agg(
        test=("test_brier", lambda x: fmt(x)), const=("test_brier_constant", lambda x: fmt(x)),
        beat=("test_brier", "size"))
    wins = (brier["test_brier"] < brier["test_brier_constant"]).groupby(
        [brier["router"], brier["model"]]).sum()
    blines = ["| Router | Candidate model | Test Brier | Constant-guess Brier | Seeds better than constant |",
              "|---|---|---|---|---|"]
    for (r, m), row in b.iterrows():
        blines.append(f"| {r} | `{m}` | {row['test']} | {row['const']} | {int(wins[(r, m)])}/{row['beat']} |")
    return lines, blines, names


def lobo_figures(lobo):
    paths = []
    for fs in ordered(lobo["feature_set"], config.FEATURE_SETS):
        sel = lobo[lobo["feature_set"] == fs]
        t = sel.groupby(["heldout", "router"])["lift"].agg(["mean", "std"]).reset_index()
        t = t.rename(columns={"heldout": "group", "mean": "lift", "std": "lift_std"})
        paths.append(plots.plot_per_benchmark(
            t, "lift", OUT / "figures" / f"lobo_lift_{fs}.png",
            f"FULL | leave-one-benchmark-out | {fs} | mean over 5 seeds",
            ylabel="Test AUC lift over random routing"))
    return paths


def main():
    rnd = pd.read_csv(OUT / "metrics_random.csv")
    lobo = pd.read_csv(OUT / "metrics_lobo.csv", dtype={"heldout": str})
    refs = pd.read_csv(OUT / "reference_policies.csv", dtype={"heldout": str})
    run_info = json.loads((OUT / "run_info.json").read_text())["invocations"][-1]
    mm_suffix = "tfidf_lr-knn"
    mm_info = json.loads((MM / f"run_info_{mm_suffix}.json").read_text())

    two_model_figs = summary.draw_figures(OUT, config.FULL)
    lobo_figs = lobo_figures(lobo)

    (best_r, best_f), best_val = best_by_validation(rnd)
    mm_lines, brier_lines, mm_routers = multimodel_tables(mm_suffix)
    r0 = rnd.iloc[0]
    held = lobo.drop_duplicates("heldout").set_index("heldout")["n_test"]

    rel = lambda p: Path(p).relative_to(OUT).as_posix()  # paths as report.md would use them
    figs = [
        (rel(p), f"Quality-vs-cost curves on the random split's test set (seed 0) for every router "
                 f"on {fs} features. The x-axis is normalized cost from always-cheap (0) to "
                 f"always-strong (1), the y-axis is mean quality; the always-cheap, always-strong, "
                 f"random and oracle policies are drawn for reference.")
        for p, fs in zip(two_model_figs, ordered(rnd["feature_set"], config.FEATURE_SETS))
    ] + [
        (rel(p), f"Grouped bars of test AUC lift over random routing for each held-out benchmark "
                 f"and each router, {fs} features, mean over 5 seeds with standard-deviation error "
                 f"bars; bars below zero mean worse than random routing on that benchmark.")
        for p, fs in zip(lobo_figs, ordered(lobo["feature_set"], config.FEATURE_SETS))
    ] + [
        (f"multimodel/figures/multimodel_tfidf_{r}_seed0.png",
         f"Multi-model routing on TF-IDF with the {r} classifiers (seed 0): test quality against "
         f"cost as lambda sweeps from 0 (cost ignored) to 1000 (always the cheapest candidate), "
         f"with the always-cheapest, always-strongest and oracle policies marked.")
        for r in mm_routers
    ]
    missing = [p for p, _ in figs if not (OUT / p).exists()]
    if missing:
        sys.exit(f"Figures missing: {missing}")

    lines = [
        "# Full results: tables and figures for the report",
        "",
        f"Built by `python scripts/report_tables.py` from the CSVs in this folder. Two-model "
        f"matrix: {run_info['ran']} of {run_info['total']} cells, seeds "
        f"{', '.join(map(str, run_info['seeds']))}, git commit `{run_info['git_commit'][:7]}` "
        f"(`run_info.json`). Multi-model: git commit `{mm_info['git_commit'][:7]}` "
        f"(`multimodel/run_info_{mm_suffix}.json`).",
        "",
        f"Cheap model `{config.CHEAP_MODEL}`, strong model `{config.STRONG_MODEL}`. "
        "Hyperparameters chosen on validation curve AUC; every number below is on test. "
        "Lift = test curve AUC minus random routing's AUC. mean ± std over seeds; "
        "Δ = mean over seeds of (router − LR) on the same seed and feature set.",
        "",
        f"## Two-model routing, random split ({int(r0['n_train']):,} / {int(r0['n_val']):,} / "
        f"{int(r0['n_test']):,} train / validation / test prompts)",
        "",
        *baseline_table(rnd, "test_auc", "Table 1a. LR baseline vs comparison routers: test curve AUC, random split"),
        "",
        *baseline_table(rnd, "lift", "Table 1b. LR baseline vs comparison routers: lift over random routing, random split"),
        "",
        f"Best by mean validation AUC: `{best_r}` on `{best_f}` ({best_val:.4f}); this is the "
        "router used for multi-model routing.",
        "",
        "**Table 3. Cost at the validation-chosen threshold (% of always-strong), random split; "
        "met = kept 95% of always-strong's quality on test**",
        "",
        *cost_table(rnd),
        "",
        "**Table 4. Reference policies, random split test sets**",
        "",
        *policy_table(refs),
        "",
        "## Two-model routing, leave-one-benchmark-out",
        "",
        "Held-out benchmarks (test prompts): " + ", ".join(f"{g} ({int(n):,})" for g, n in held.items())
        + ". mean ± std over all 35 runs (7 held-out benchmarks × 5 seeds), each benchmark "
        "counting equally; Δ pairs each run with LR's on the same seed and held-out benchmark. "
        "The ± shows how much lift moves from one unseen benchmark to another; it is not seed noise.",
        "",
        *baseline_table(lobo, "lift", "Table 2. LR baseline vs comparison routers: lift over random routing, leave-one-benchmark-out",
                        by_benchmark=True),
        "",
        "## Multi-model routing (TF-IDF, candidates on the training cost-quality frontier)",
        "",
        "**Table 5. Multi-model routing on test (cost as % of always-strongest). λ = 0 and the λ chosen on validation are fair operating points; rows marked optimistic choose λ by looking at test results.**",
        "",
        *mm_lines,
        "",
        "**Table 6. Per-candidate classifiers: test Brier score (lower is better) vs always "
        "predicting the training accuracy**",
        "",
        *brier_lines,
        "",
        "## Figures (paths relative to `results/full/`) and alt text",
        "",
        *[f"- `{p}`: {alt}" for p, alt in figs],
        "",
        "Sources: `metrics_random.csv`, `metrics_lobo.csv`, `reference_policies.csv`, "
        f"`multimodel/policies_{mm_suffix}.csv`, "
        f"`multimodel/brier_{mm_suffix}.csv`, "
        f"`multimodel/selected_{mm_suffix}.csv`, "
        "`multimodel/curves/`.",
        "",
    ]
    path = OUT / "report_tables.md"  # not summary.md: main.py --full writes that one
    path.write_text("\n".join(lines))
    print(f"Wrote {path.relative_to(config.ROOT)} and {len(figs)} figure paths checked")


if __name__ == "__main__":
    main()
