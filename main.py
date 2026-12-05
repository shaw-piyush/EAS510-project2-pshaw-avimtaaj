"""Single entry point for the project.

    python main.py          # SAMPLE profile on data/sample/, offline, < 5 min on CPU
    python main.py --full   # FULL profile: the whole experiment matrix -> results/full/

The sample run (PRD 3.2, 7.8) runs every router on the random split and
logistic regression on leave-one-benchmark-out, with the SAMPLE grids and
one seed. It recomputes everything on each run and writes to results/sample/:
the metrics CSVs, reference policies, test curves and predictions,
figures/, analysis/ (src/analysis.py), summary.md (also printed) and
run_info.json with the runtime and peak memory.

The full run writes the same files to results/full/. It resumes: finished
cells are skipped, so rerunning after an interruption only runs what's
missing, and the figures, analysis and summary are redrawn from every
finished cell.

Development flags narrow a run (PRD 7.8), e.g.
    python main.py --full --routers lr --settings lobo --seeds 0
With the sample, flags replace its plan with exactly what they ask for.
--results-dir writes somewhere else, e.g. an empty folder for the results
freeze rerun (PRD Dec 2), so nothing is skipped.

This file never uses the network (CLAUDE.md rule 9).
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import config


def _csv(cast=str):
    return lambda s: [cast(x) for x in s.split(",") if x]


def _shown(path):
    """A path relative to the repo when it's inside it (shorter to read)."""
    try:
        return path.relative_to(config.ROOT)
    except ValueError:
        return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="RouterBench router experiments")
    parser.add_argument("--full", action="store_true",
                        help="run the FULL profile on data/raw/ instead of the sample")
    parser.add_argument("--routers", type=_csv(), default=None,
                        help="comma-separated routers (default: every registered router)")
    parser.add_argument("--settings", type=_csv(), default=None,
                        help="comma-separated settings: random, lobo (default: both)")
    parser.add_argument("--seeds", type=_csv(int), default=None,
                        help="comma-separated seeds (default: the profile's seeds)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="write results here instead of the profile's folder")
    return parser.parse_args(argv)


def sample_plan(args):
    """(routers, settings) for each run_all call of the sample run.

    PRD 7.8: every router on the random split, plus logistic regression on
    leave-one-benchmark-out (one router keeps the held-out part fast).
    None means "every registered router". Development flags replace the plan.
    """
    if args.routers or args.settings:
        return [(args.routers, args.settings)]
    return [(None, ["random"]), (["lr"], ["lobo"])]


# Files a sample run writes. Only these are removed before the next run;
# anything else in results/sample/ is left alone.
SAMPLE_OUTPUTS = ["metrics_random.csv", "metrics_lobo.csv", "reference_policies.csv",
                  "run_info.json", "summary.md"]
SAMPLE_OUTPUT_GLOBS = ["curves/*.csv", "predictions/*.csv.gz", "figures/*.png",
                       "analysis/*.csv", "analysis/analysis.md"]


def clear_sample_outputs(out_dir):
    """Remove the previous sample run's outputs so every cell is recomputed.

    run_all skips cells already in the metrics files, which is right for the
    overnight full run but would make a second `python main.py` replay saved
    results, and the brief says replaying doesn't count (PRD 3.2). Never
    used on results/full/ (PRD 0.7).
    """
    for name in SAMPLE_OUTPUTS:
        (out_dir / name).unlink(missing_ok=True)
    for pattern in SAMPLE_OUTPUT_GLOBS:
        for path in out_dir.glob(pattern):
            path.unlink()


def run_sample(args, profile, t_start, argv):
    if not config.SAMPLE_CSV.exists():
        print(f"{_shown(config.SAMPLE_CSV)} is missing. It is part of the "
              "repository; restore it with git, or rebuild it (needs the full data and the "
              "embedding cache) with:\n    python data/make_sample.py", file=sys.stderr)
        return 1

    out = profile["results_dir"]
    # The sample run clears its previous outputs first, so it must never
    # point at the full results (PRD 0.7).
    if Path(out).resolve() == config.RESULTS_FULL.resolve():
        print("The sample run clears its output folder first, so it won't write to "
              f"{_shown(config.RESULTS_FULL)}/. Use --full, or another --results-dir.",
              file=sys.stderr)
        return 1

    # Imported here so --help and the missing-data exits stay fast.
    from src import data, experiment

    clear_sample_outputs(out)
    df = data.load_sample()
    print(f"Sample: {len(df):,} prompts in {df['group'].nunique()} benchmark groups")
    for router_names, settings in sample_plan(args):
        experiment.run_all(df, profile, out, router_names=router_names, settings=settings,
                           seeds=args.seeds)
    runtime, peak = finish(df, profile, out, t_start, argv)
    print(f"Done in {runtime:.0f} s (limit 300 s), peak memory {peak:.0f} MB. "
          f"Results in {_shown(out)}/")
    return 0


def finish(df, profile, out, t_start, argv):
    """After the runs: figures, analysis tables, summary.md (printed), and the
    whole command's runtime and memory in run_info.json. Returns (runtime, peak).

    Everything here reads the files the runs saved, so the printed numbers,
    tables and figures can't disagree with the metrics CSVs.
    """
    from src import analysis, runinfo, summary

    summary.draw_figures(out, profile)
    analysis.run(df, out, profile)
    runtime, peak, commit = (time.perf_counter() - t_start, runinfo.peak_memory_mb(),
                             runinfo.git_commit())
    text = summary.write(out, profile, len(df), runtime, peak, commit)
    # Each run_all call records its own invocation; this is the whole
    # command, for the README's measured-resources section (PRD 3.4).
    info_path = out / "run_info.json"
    info = json.loads(info_path.read_text())
    info["main"] = {
        "command": " ".join(["python main.py", *(sys.argv[1:] if argv is None else argv)]),
        "runtime_s": round(runtime, 1),
        "peak_memory_mb": peak,
        "git_commit": commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print()
    print(text)
    return runtime, peak


def main(argv=None):
    t_start = time.perf_counter()
    args = parse_args(argv)
    profile = config.FULL if args.full else config.SAMPLE
    if args.results_dir is not None:
        profile = dict(profile, results_dir=args.results_dir)
    print(f"Profile: {profile['name']}")
    print(f"  seeds:          {args.seeds or profile['seeds']}")
    print(f"  svd_components: {profile['svd_components']}")
    print(f"  results_dir:    {_shown(profile['results_dir'])}")

    if not args.full:
        return run_sample(args, profile, t_start, argv)

    if not config.RAW_PICKLE.exists():
        print(f"{_shown(config.RAW_PICKLE)} is missing. Download it with:\n"
              "    python data/download.py", file=sys.stderr)
        return 1

    # Imported here so the missing-data exit (and --help) stays fast and light.
    from src import data, experiment

    df = data.load_data(verbose=True)
    out = profile["results_dir"]
    try:
        counts = experiment.run_all(df, profile, out, router_names=args.routers,
                                    settings=args.settings, seeds=args.seeds)
    except RuntimeError as err:
        # A saved cell was made with other settings (config changed since).
        # Results are never overwritten; say how to get a fresh run.
        print(f"{err}\nTo rerun with the current config, write to an empty folder:\n"
              "    python main.py --full --results-dir <empty folder>", file=sys.stderr)
        return 1
    finish(df, profile, out, t_start, argv)
    print(f"Done: {counts['ran']} cells run, {counts['skipped']} already finished, "
          f"{counts['total']} in total. Results in {_shown(out)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
