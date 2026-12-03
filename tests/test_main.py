"""Tests for the sample run (`python main.py`) and src/summary.py.

A synthetic sample.csv in the same format as data/sample/ (two benchmark
groups, wording predicts y) and tiny grids, so every test runs in seconds.
The embedding file is pointed at a missing path, so the embedding feature
set is skipped here; tests/test_make_sample.py covers the real sample files.
"""

import json

import numpy as np
import pandas as pd
import pytest

import config
import main
from src import experiment, routers, summary

TINY_GRIDS = {
    "lr": {"C": [1], "max_iter": [2000]},
    "knn": {"n_neighbors": [5], "weights": ["uniform"]},
    "kmeans": {"n_clusters": [2], "n_init": [2]},   # the sample has 2 distinct texts
    "hgb": {"learning_rate": [0.1], "max_leaf_nodes": [15], "max_iter": [20],
            "early_stopping": [False]},
    "rf": {"n_estimators": [10], "max_depth": [None], "min_samples_leaf": [1], "n_jobs": [1]},
    "mlp": {"hidden_layer_sizes": [(16,)], "alpha": [1e-3], "early_stopping": [True],
            "max_iter": [200]},
}


def write_sample(path, n=800, seed=0):
    rng = np.random.default_rng(seed)
    easy = rng.random(n) < 0.5
    text = np.where(easy, "simple short question about facts",
                    "hard multi step proof with integrals and lemmas")
    y = np.where(rng.random(n) < 0.9, easy, ~easy).astype(float)
    pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(n)],
        "prompt": [repr([str(t)]) for t in text],     # stored as str(list of turns)
        "group": np.where(np.arange(n) % 2 == 0, "g1", "g2"),
        config.CHEAP_MODEL: y,
        config.CHEAP_MODEL + "|total_cost": 0.1,
        config.STRONG_MODEL: 1.0,
        config.STRONG_MODEL + "|total_cost": 1.0,
    }).to_csv(path, index=False)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """A synthetic sample and a SAMPLE profile writing to tmp_path/out."""
    write_sample(tmp_path / "sample.csv")
    monkeypatch.setattr(config, "SAMPLE_CSV", tmp_path / "sample.csv")
    monkeypatch.setattr(config, "SAMPLE_EMBEDDINGS", tmp_path / "no_embeddings.npy")
    out = tmp_path / "out"
    monkeypatch.setattr(config, "SAMPLE", dict(config.SAMPLE, svd_components=2,
                                               grids=TINY_GRIDS, results_dir=out))
    return out


def test_sample_run_follows_the_plan_and_writes_labeled_outputs(sample, capsys):
    assert main.main([]) == 0
    rnd = pd.read_csv(sample / "metrics_random.csv")
    lobo = pd.read_csv(sample / "metrics_lobo.csv")
    # PRD 7.8: every router on the random split, logistic regression held out.
    assert set(rnd["router"]) == set(routers.ROUTERS)
    assert set(rnd["feature_set"]) == {"tfidf", "handbuilt"} and set(rnd["seed"]) == {0}
    assert set(lobo["router"]) == {"lr"} and set(lobo["heldout"]) == {"g1", "g2"}
    for fs in ("tfidf", "handbuilt"):
        assert (sample / "figures" / f"quality_cost_random_{fs}_seed0.png").stat().st_size > 0
    text = (sample / "summary.md").read_text()
    assert text.startswith("# SAMPLE run") and "Not the report's results" in text
    info = json.loads((sample / "run_info.json").read_text())
    assert len(info["invocations"]) == 2 and info["main"]["command"] == "python main.py"
    assert info["main"]["runtime_s"] > 0 and info["main"]["peak_memory_mb"] > 0
    printed = capsys.readouterr().out
    assert "Lift over random routing" in printed and "peak memory" in printed


def test_summary_numbers_come_from_the_saved_metrics(sample):
    main.main([])
    rnd = pd.read_csv(sample / "metrics_random.csv")
    text = (sample / "summary.md").read_text()
    row = rnd[(rnd["router"] == "knn") & (rnd["feature_set"] == "handbuilt")].iloc[0]
    knn_line = next(line for line in text.splitlines() if line.startswith("| knn |"))
    assert f"{row['lift']:+.4f}" in knn_line


def test_second_sample_run_recomputes_instead_of_replaying(sample):
    main.main([])
    stale = sample / "curves" / "random_tfidf_lr_seed9.csv"
    stale.write_text("x,quality\n")
    keep = sample / "notes.txt"
    keep.write_text("not a run output")
    main.main([])
    info = json.loads((sample / "run_info.json").read_text())
    # Only this run's two invocations, and both computed every cell.
    assert [i["skipped"] for i in info["invocations"]] == [0, 0]
    assert all(i["ran"] == i["total"] > 0 for i in info["invocations"])
    assert not stale.exists() and keep.exists()


def test_development_flags_replace_the_sample_plan(sample):
    assert main.main(["--routers", "lr", "--settings", "random"]) == 0
    assert set(pd.read_csv(sample / "metrics_random.csv")["router"]) == {"lr"}
    assert not (sample / "metrics_lobo.csv").exists()


def test_missing_sample_says_how_to_get_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "SAMPLE_CSV", tmp_path / "missing.csv")
    assert main.main([]) == 1
    assert "python data/make_sample.py" in capsys.readouterr().err


def test_sample_plan_without_and_with_flags():
    assert main.sample_plan(main.parse_args([])) == [(None, ["random"]), (["lr"], ["lobo"])]
    assert main.sample_plan(main.parse_args(["--routers", "knn"])) == [(["knn"], None)]


def test_summary_shows_mean_and_std_over_several_seeds(tmp_path):
    write_sample(tmp_path / "sample.csv")
    from src import data
    df = data.load_sample(tmp_path / "sample.csv")
    prof = dict(config.SAMPLE, svd_components=2, grids=TINY_GRIDS)
    experiment.run_all(df, prof, tmp_path, router_names=["lr"], feature_sets=["handbuilt"],
                       settings=["random"], seeds=[0, 1], log=lambda *a: None)
    text = summary.write(tmp_path, prof, len(df), runtime_s=1.0, peak_mb=1.0)
    lr_line = next(line for line in text.splitlines() if line.startswith("| lr |"))
    assert "±" in lr_line and "met " in text and "2 seeds (0, 1)" in text


def test_run_all_keeps_other_keys_in_run_info(tmp_path):
    write_sample(tmp_path / "sample.csv")
    from src import data
    df = data.load_sample(tmp_path / "sample.csv")
    (tmp_path / "run_info.json").write_text(json.dumps({"invocations": [], "main": {"x": 1}}))
    experiment.run_all(df, dict(config.SAMPLE, svd_components=2, grids=TINY_GRIDS), tmp_path,
                       router_names=["lr"], feature_sets=["handbuilt"], settings=["random"],
                       log=lambda *a: None)
    info = json.loads((tmp_path / "run_info.json").read_text())
    assert info["main"] == {"x": 1} and len(info["invocations"]) == 1
