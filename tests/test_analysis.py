"""Tests for src/analysis.py and the analysis step of main.py.

Hand-made inputs check each table's arithmetic; a tiny real run (the
synthetic sample from test_main.py) checks the tables agree with the saved
metrics and that importance refits the model the run selected.
"""

import json

import numpy as np
import pandas as pd
import pytest

import config
import main
from src import analysis, data, experiment
from test_main import TINY_GRIDS, write_sample


@pytest.fixture
def tiny_run(tmp_path):
    """Every router on the random split (2 seeds) and LR held out, on the
    synthetic sample; returns (df, out_dir, profile)."""
    write_sample(tmp_path / "sample.csv")
    df = data.load_sample(tmp_path / "sample.csv")
    prof = dict(config.SAMPLE, svd_components=2, grids=TINY_GRIDS)
    out = tmp_path / "out"
    quiet = dict(feature_sets=["tfidf", "handbuilt"], log=lambda *a: None)
    experiment.run_all(df, prof, out, settings=["random"], seeds=[0, 1], **quiet)
    experiment.run_all(df, prof, out, router_names=["lr"], settings=["lobo"], seeds=[0, 1],
                       **quiet)
    return df, out, prof


def test_random_cost95_is_the_cheapest_point_on_the_random_line():
    # qc 0.5, qs 1.0: 95% of 1.0 needs p = (0.95 - 0.5) / 0.5 = 0.9 sent to strong,
    # costing 0.1 + 0.9 * (1.0 - 0.1) = 0.91 of always-strong's 1.0.
    assert analysis.random_cost95_pct(0.5, 1.0, 0.1, 1.0) == pytest.approx(91.0)
    # Cheap already reaches the target: send nothing to strong.
    assert analysis.random_cost95_pct(0.96, 1.0, 0.1, 1.0) == pytest.approx(10.0)


def test_hard_queries_shares_by_hand():
    pred = pd.DataFrame({
        "q_cheap":   [0, 0, 1, 0, 1, 1],
        "q_strong":  [1, 1, 1, 0, 0, 1],
        "to_strong": [True, False, False, True, True, True],
    })
    out = analysis.hard_queries({("lr", "tfidf", 0): pred}).set_index("outcome")
    assert out.loc["all", "share_to_strong_at_t_mean"] == pytest.approx(4 / 6)
    assert out.loc["only_strong_right", "share_of_test"] == pytest.approx(2 / 6)
    assert out.loc["only_strong_right", "share_to_strong_at_t_mean"] == pytest.approx(0.5)
    assert out.loc["both_right", "share_to_strong_at_t_mean"] == pytest.approx(0.5)
    assert out.loc["both_wrong", "share_to_strong_at_t_mean"] == 1.0
    assert out.loc["only_cheap_right", "share_to_strong_at_t_mean"] == 1.0


def _metrics_rows(lifts):
    """Metrics rows for features_vs_models from {(setting, heldout, router, fs): [lift per seed]}."""
    rows = []
    for (setting, heldout, router, fs), values in lifts.items():
        for seed, lift in enumerate(values):
            rows.append(dict(setting=setting, heldout=heldout, seed=seed, router=router,
                             feature_set=fs, lift=lift, test_auc=0.7, roc_auc=0.6,
                             cost95_test_pct=80.0, cost_pct_at_t=80.0, quality_at_t=0.76,
                             q_always_strong=0.8, met_target_at_t=seed == 0))
    return pd.DataFrame(rows)


def test_features_vs_models_means_ranges_and_seed_std():
    m = _metrics_rows({
        ("random", "", "lr", "tfidf"): [0.010, 0.012],
        ("random", "", "lr", "handbuilt"): [0.006, 0.008],
        ("random", "", "knn", "tfidf"): [0.020, 0.022],
        ("random", "", "knn", "handbuilt"): [0.016, 0.018],
    })
    fvm = analysis.features_vs_models(m)
    cell = fvm.set_index(["router", "feature_set"]).loc[("knn", "tfidf")]
    assert cell["lift_mean"] == pytest.approx(0.021)
    assert cell["seed_std"] == pytest.approx(np.std([0.020, 0.022], ddof=1))
    assert cell["met_at_t"] == 1 and cell["quality_frac_at_t_mean"] == pytest.approx(0.95)
    s = analysis.features_vs_models_summary(fvm).iloc[0]
    # Router means 0.009 (lr) and 0.019 (knn); feature-set means 0.016 and 0.012.
    assert s["router_means_range"] == pytest.approx(0.010) and s["best_router"] == "knn"
    assert s["feature_set_means_range"] == pytest.approx(0.004)
    assert s["best_feature_set"] == "tfidf" and s["best_cell"] == "knn / tfidf"


def test_lobo_seed_std_is_measured_within_each_heldout_benchmark():
    # Benchmarks differ by 0.1, seeds by 0.002: seed noise must not absorb the benchmarks.
    m = _metrics_rows({("lobo", "g1", "lr", "tfidf"): [0.050, 0.052],
                       ("lobo", "g2", "lr", "tfidf"): [-0.050, -0.048]})
    cell = analysis.features_vs_models(m).iloc[0]
    assert cell["seed_std"] == pytest.approx(np.std([0.050, 0.052], ddof=1))
    assert cell["lift_std"] > 0.05


def test_tables_agree_with_the_saved_run(tiny_run):
    df, out, prof = tiny_run
    paths = analysis.run(df, out, prof)
    a = out / "analysis"
    assert {p.name for p in paths} >= {"features_vs_models.csv", "per_benchmark.csv",
                                       "hard_queries.csv", "importance_handbuilt.csv",
                                       "lobo_by_benchmark.csv", "analysis.md"}
    rnd = pd.read_csv(out / "metrics_random.csv")
    lobo = pd.read_csv(out / "metrics_lobo.csv", dtype={"heldout": str})
    refs = pd.read_csv(a / "reference_points.csv", dtype={"heldout": str},
                       keep_default_na=False)

    # The whole test set's within-lift is the run's own lift (scores are saved
    # rounded to 6 decimals, hence the tolerance).
    pb = pd.read_csv(a / "per_benchmark.csv")
    all_rows = pb[pb["group"] == "ALL"].set_index(["router", "feature_set"])
    saved = rnd.groupby(["router", "feature_set"])["lift"].mean()
    assert np.allclose(all_rows["within_lift_mean"].loc[saved.index], saved, atol=1e-5)
    # Benchmark shares to strong come from the predictions.
    pred = pd.read_csv(out / "predictions" / "random_handbuilt_lr_seed0.csv.gz")
    row = pb[(pb["router"] == "lr") & (pb["feature_set"] == "handbuilt") & (pb["group"] == "g1")]
    seed1 = pd.read_csv(out / "predictions" / "random_handbuilt_lr_seed1.csv.gz")
    expected = np.mean([p.loc[p["group"] == "g1", "to_strong"].mean() for p in (pred, seed1)])
    assert row["share_to_strong_at_t_mean"].iloc[0] == pytest.approx(expected)

    # Every run's lift is at most the perfect classifier's on the same test split.
    key = ["setting", "heldout", "seed"]
    both = pd.concat([rnd.assign(heldout=""), lobo]).merge(refs, on=key)
    assert len(both) == len(rnd) + len(lobo)
    assert (both["lift"] <= both["perfect_lift"] + 1e-12).all()

    # Importance refits exactly the model the run selected (same validation AUC).
    imp = pd.read_csv(a / "importance_handbuilt.csv")
    assert set(imp["seed"]) == {0, 1} and len(imp) == 2 * len(config.HANDBUILT_FEATURES)
    assert np.allclose(imp["val_auc_refit"], imp["val_auc_run"], atol=1e-12)
    # A column that's constant in this data (no digits anywhere) can't matter.
    assert (imp.loc[imp["feature"] == "n_digits", "importance_mean"] == 0).all()

    md = (a / "analysis.md").read_text()
    assert "features_vs_models.csv" in md and "GSM8K" in md


def test_importance_picks_the_tree_router_by_validation_never_test(tiny_run):
    df, out, prof = tiny_run
    rnd = pd.read_csv(out / "metrics_random.csv")
    rnd = rnd[rnd["feature_set"] == "handbuilt"].copy()
    # Make rf look better on test and hgb better on validation.
    rnd.loc[rnd["router"] == "rf", ["val_auc", "test_auc"]] = [0.1, 0.99]
    rnd.loc[rnd["router"] == "hgb", ["val_auc", "test_auc"]] = [0.9, 0.01]
    imp = analysis.importance_handbuilt(df, rnd, prof, log=lambda *a: None)
    assert set(imp["router"]) == {"hgb"}


def test_sample_run_writes_the_analysis(sample):
    assert main.main([]) == 0
    a = sample / "analysis"
    assert (a / "features_vs_models.csv").exists() and (a / "analysis.md").exists()
    assert "analysis/analysis.md" in (sample / "summary.md").read_text()


def test_results_dir_flag_and_the_sample_never_writes_to_full(sample, tmp_path, monkeypatch,
                                                               capsys):
    other = tmp_path / "elsewhere"
    assert main.main(["--results-dir", str(other), "--routers", "lr", "--settings",
                      "random"]) == 0
    assert (other / "metrics_random.csv").exists()
    monkeypatch.setattr(config, "RESULTS_FULL", tmp_path / "full")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "metrics_random.csv").write_text("keep me")
    assert main.main(["--results-dir", str(tmp_path / "full")]) == 1
    assert (tmp_path / "full" / "metrics_random.csv").read_text() == "keep me"
    assert "won't write" in capsys.readouterr().err


def test_full_run_writes_everything_and_explains_a_config_change(tmp_path, monkeypatch,
                                                                 capsys):
    write_sample(tmp_path / "sample.csv")
    df = data.load_sample(tmp_path / "sample.csv")
    (tmp_path / "raw.pkl").write_text("stand-in: load_data is replaced below")
    monkeypatch.setattr(config, "RAW_PICKLE", tmp_path / "raw.pkl")
    monkeypatch.setattr(data, "load_data", lambda verbose=True: df)
    monkeypatch.setattr(config, "EMB_CACHE", tmp_path / "no_embeddings.npy")
    out = tmp_path / "full"
    monkeypatch.setattr(config, "FULL", dict(config.FULL, svd_components=2, grids=TINY_GRIDS,
                                             results_dir=out))
    flags = ["--full", "--routers", "lr,hgb", "--settings", "random", "--seeds", "0"]
    assert main.main(flags) == 0
    assert (out / "summary.md").read_text().startswith("# FULL run")
    assert (out / "analysis" / "features_vs_models.csv").exists()
    info = json.loads((out / "run_info.json").read_text())
    assert info["main"]["command"].startswith("python main.py --full")

    # Change LR's grid: the saved LR rows no longer match, so the run stops
    # with instructions instead of a traceback, and nothing is overwritten.
    before = (out / "metrics_random.csv").read_text()
    grids = dict(TINY_GRIDS, lr={"C": [0.5], "max_iter": [2000]})
    monkeypatch.setattr(config, "FULL", dict(config.FULL, grids=grids))
    assert main.main(flags) == 1
    assert "--results-dir" in capsys.readouterr().err
    assert (out / "metrics_random.csv").read_text() == before


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """The synthetic sample and SAMPLE profile from test_main.py's fixture."""
    write_sample(tmp_path / "sample.csv")
    monkeypatch.setattr(config, "SAMPLE_CSV", tmp_path / "sample.csv")
    monkeypatch.setattr(config, "SAMPLE_EMBEDDINGS", tmp_path / "no_embeddings.npy")
    out = tmp_path / "out"
    monkeypatch.setattr(config, "SAMPLE", dict(config.SAMPLE, svd_components=2,
                                               grids=TINY_GRIDS, results_dir=out))
    return out
