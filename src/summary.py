"""What `python main.py` prints and saves once the experiment has run (PRD 3.2, 7.10).

    from src import summary
    summary.draw_figures(out_dir, profile)                       # figures/*.png
    text = summary.write(out_dir, profile, n_rows, runtime_s, peak_mb)   # summary.md

Both read only the files experiment.run_all saved in out_dir, so the printed
numbers, summary.md and the figures can never disagree with the CSVs. With
several seeds a cell shows mean ± standard deviation over seeds; with one
seed (the sample run) it shows the value.
"""

import pandas as pd

import config
from src import plots, routers
from src.experiment import cell_name


def _read(path):
    if not path.exists():
        return pd.DataFrame()
    # keep_default_na=False keeps the random setting's empty `heldout` as "".
    return pd.read_csv(path, dtype={"heldout": str}, keep_default_na=False)


def load(out_dir):
    """metrics_random, metrics_lobo and reference_policies (empty if absent)."""
    return (_read(out_dir / "metrics_random.csv"), _read(out_dir / "metrics_lobo.csv"),
            _read(out_dir / "reference_policies.csv"))


def _fmt(values, spec):
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return "n/a"
    text = format(values.mean(), spec)
    if len(values) > 1:
        text += " ± " + format(values.std(ddof=1), spec.lstrip("+"))
    return text


def _cost_at_t(rows):
    """Cost at the validation-chosen threshold, and whether 95% quality was met."""
    met, n = int(rows["met_target_at_t"].astype(bool).sum()), len(rows)
    verdict = ("met" if met else "missed") if n == 1 else f"met {met}/{n}"
    return f"{_fmt(rows['cost_pct_at_t'], '.1f')} ({verdict})"


def _ordered(present, order):
    return [x for x in order if x in set(present)] + sorted(set(present) - set(order))


def _table(metrics, row_col, row_label, cell):
    """Markdown table: one row per value of row_col, one column per feature set."""
    rows = (_ordered(metrics[row_col], list(routers.ROUTERS)) if row_col == "router"
            else list(dict.fromkeys(metrics[row_col])))       # held-out: run order
    cols = _ordered(metrics["feature_set"], config.FEATURE_SETS)
    lines = [f"| {row_label} | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for r in rows:
        cells = []
        for fs in cols:
            sel = metrics[(metrics[row_col] == r) & (metrics["feature_set"] == fs)]
            cells.append(cell(sel) if len(sel) else "n/a")
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    return lines


def _policies_table(refs):
    """Quality and cost of the reference policies on the random split's test sets."""
    refs = refs[refs["setting"] == "random"].copy()
    strong = refs[refs["policy"] == "always_strong"].set_index("seed")["cost"]
    refs["cost_pct"] = 100 * refs["cost"] / refs["seed"].map(strong)
    lines = ["| Policy | Quality | Cost (% of always-strong) |", "|---|---|---|"]
    for p in ["always_cheap", "always_strong", "random", "oracle"]:
        sel = refs[refs["policy"] == p]
        lines.append(f"| {p.replace('_', '-')} | {_fmt(sel['quality'], '.4f')} | "
                     f"{_fmt(sel['cost_pct'], '.1f')} |")
    return lines


def write(out_dir, profile, n_rows, runtime_s, peak_mb, commit=None):
    """Write summary.md in out_dir and return its text (main.py prints it)."""
    rnd, lobo, refs = load(out_dir)
    seeds = sorted({int(s) for m in (rnd, lobo) if len(m) for s in m["seed"]})
    seed_text = f"{len(seeds)} seed{'s' if len(seeds) != 1 else ''} ({', '.join(map(str, seeds))})"
    if profile["name"] == "sample":
        lines = [
            "# SAMPLE run: pipeline check on the bundled sample",
            "",
            f"**Not the report's results.** {n_rows:,} prompts from `data/sample/`, {seed_text}, "
            "and the SAMPLE grids (one or two values per setting). This run shows the whole "
            "workflow working end to end; the report's numbers come from "
            "`python main.py --full` (`results/full/`).",
        ]
    else:
        lines = [f"# {profile['name'].upper()} run", "",
                 f"{n_rows:,} prompts, {seed_text}, {profile['name'].upper()} grids."]
    lines += [
        "",
        f"Cheap model `{config.CHEAP_MODEL}`, strong model `{config.STRONG_MODEL}`. "
        "Hyperparameters are chosen on validation curve AUC; every number below is measured "
        "on the test split. Lift = test curve AUC minus random routing's AUC (above 0 beats "
        "random). Cost is the share of always-strong's cost when the threshold chosen on "
        "validation is applied to test, and whether that kept 95% of always-strong's quality.",
    ]
    if len(rnd):
        r0 = rnd.iloc[0]
        lines += [
            "",
            f"## Random split ({r0['n_train']:,} / {r0['n_val']:,} / {r0['n_test']:,} "
            "train / validation / test prompts)",
            "",
            "Lift over random routing:",
            "",
            *_table(rnd, "router", "Router", lambda s: _fmt(s["lift"], "+.4f")),
            "",
            "Cost at the validation-chosen threshold (% of always-strong):",
            "",
            *_table(rnd, "router", "Router", _cost_at_t),
            "",
            "Reference policies on the same test split:",
            "",
            *_policies_table(refs),
        ]
    if len(lobo):
        sizes = lobo.drop_duplicates("heldout").set_index("heldout")["n_test"]
        held = ", ".join(f"{g} ({n:,})" for g, n in sizes.items())
        several = lobo["router"].nunique() > 1
        lines += [
            "",
            f"## Leave-one-benchmark-out ({', '.join(_ordered(lobo['router'], list(routers.ROUTERS)))})",
            "",
            f"Each row holds out one benchmark as the whole test set: {held} prompts. Only "
            f"benchmarks with at least {config.HELDOUT_MIN_ROWS} prompts and "
            f"{config.HELDOUT_MIN_CHEAP_RIGHT} each of cheap-right and cheap-wrong are held "
            "out (D3).",
            "",
        ]
        # With several routers (the full run), one row per router first; the
        # per-benchmark table then averages over routers and says so.
        if several:
            lines += ["Lift over random routing, per router (over held-out benchmarks and seeds):",
                      "", *_table(lobo, "router", "Router", lambda s: _fmt(s["lift"], "+.4f")), ""]
        lines += [
            "Lift over random routing, per held-out benchmark"
            + (" (over routers and seeds):" if several else ":"),
            "",
            *_table(lobo, "heldout", "Held out", lambda s: _fmt(s["lift"], "+.4f")),
        ]
    lines += [
        "",
        f"Runtime {runtime_s:.0f} s, peak memory {peak_mb:.0f} MB"
        + (f", git commit `{commit}`" if commit else "") + ".",
        "Source: `metrics_random.csv`, `metrics_lobo.csv` and `reference_policies.csv` in "
        "this folder; figures in `figures/`; analysis tables in `analysis/analysis.md`.",
        "",
    ]
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text)
    return text


def draw_figures(out_dir, profile):
    """One quality-vs-cost figure per feature set: every router on the first
    seed's random split, with the reference policies. Returns the paths."""
    rnd, _, refs = load(out_dir)
    if rnd.empty:
        return []
    seed = int(rnd["seed"].min())
    rnd = rnd[rnd["seed"] == seed]
    ref = refs[(refs["setting"] == "random") & (refs["seed"] == seed)].set_index("policy")
    paths = []
    for fs in _ordered(rnd["feature_set"], config.FEATURE_SETS):
        names = _ordered(rnd.loc[rnd["feature_set"] == fs, "router"], list(routers.ROUTERS))
        curves = {r: pd.read_csv(out_dir / "curves" / f"{cell_name('random', '', seed, fs, r)}.csv")
                  for r in names}
        title = f"{profile['name'].upper()} | random split | {fs} | seed {seed}"
        paths.append(plots.plot_quality_cost(
            curves, ref, out_dir / "figures" / f"quality_cost_random_{fs}_seed{seed}.png", title))
    return paths
