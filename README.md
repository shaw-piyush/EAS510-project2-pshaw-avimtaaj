# Features or Models? LLM Routers on RouterBench

EAS 510 Project 2 (Fall 2026) · Piyush Ranjan Shaw and Avimta Ajit Shahane

## What the project does

An LLM router decides, prompt by prompt, whether a cheap model is good enough or the prompt should go to a strong, expensive one. We route between **Mixtral-8x7B** (cheap) and **GPT-4** (strong) on [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) (0-shot). RouterBench stores every model's scored answer to every prompt, so a router can be evaluated offline: no LLM is ever called.

The question is **which matters more, the features or the model**. We cross three ways of representing a prompt:

- TF-IDF with SVD;
- 13 hand-built text features;
- frozen MiniLM sentence embeddings (no fine-tuning).

with these routers:

- a logistic regression baseline;
- kNN;
- k-means cluster routing;
- gradient boosting, with a random forest check;
- an MLP.

Every combination is tested on a random split and on leave-one-benchmark-out splits, which check whether a router generalizes to a benchmark it never saw.

Routers are compared by:

- the area under the quality-vs-cost curve and its lift over random routing;
- the cost needed to reach 95% of GPT-4's quality, at a threshold chosen on validation.

An extension routes among more than two models.

## Results

The final report is [`report.md`](report.md). Its numbers come from these files:

| File | Contents |
|---|---|
| [`results/full/report_tables.md`](results/full/report_tables.md) | The report's tables, with the figure list |
| [`results/full/summary.md`](results/full/summary.md) | Summary printed by `python main.py --full` |
| [`results/full/analysis/analysis.md`](results/full/analysis/analysis.md) | Features-vs-models, per-benchmark, hard-query and feature-importance tables |
| [`results/full/metrics_random.csv`](results/full/metrics_random.csv), [`results/full/metrics_lobo.csv`](results/full/metrics_lobo.csv) | One row per experiment cell |
| [`results/full/multimodel/`](results/full/multimodel/) | Multi-model extension |

The two-model results were produced at commit `557f64e` (tag `results-freeze`), and the multi-model results at commit `ae8b600`. The `run_info` JSON files next to the results record the commit, package versions, settings, runtime and peak memory of each run.

## Environment

- **Tested on:** Python 3.14.6, macOS 26.6.2, Apple silicon (arm64), CPU only (`results/sample/run_info.json`, `results/full/run_info.json`). The multi-model runs were made on macOS 27.2.1 (`results/full/multimodel/run_info_*.json`). The sample run was also checked on Linux (Debian 13 in Docker, arm64); the full run wasn't. Not tested on Windows.
- **No GPU, no credentials.** Only `data/download.py` and `src/embed.py` use the network; `python main.py` and everything else run offline.
- **Dependencies:** pinned in [`requirements.txt`](requirements.txt): numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, huggingface_hub 2.4.0 and pytest 9.2.0, plus what they pull in. The packages for computing embeddings are separate (see [Embeddings](#2-embeddings)); the sample run doesn't need them.

## Quick start: the sample run

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m pytest     # unit tests; no data download or network needed
```

`python main.py` runs the whole workflow on the bundled sample in `data/sample/` (2,000 prompts from 9 benchmark groups):

1. every router with every feature set on the random split (seed 0, 1,400 / 300 / 300 train / validation / test prompts), 18 runs;
2. logistic regression on leave-one-benchmark-out, holding out MMLU and HellaSwag, 6 runs;
3. figures, analysis tables and `summary.md`, which it also prints.

It uses small hyperparameter grids (one or two values per setting), so these are a pipeline check, **not the report's results**.

**Measured:** 11 s and 350 MB peak memory (`results/sample/run_info.json`, entry `main`). The limit is 5 minutes.

### Expected sample output

From [`results/sample/summary.md`](results/sample/summary.md):

| Quantity | Expected |
|---|---|
| Always-cheap quality, cost (% of always-strong) | 0.5400, 4.9 |
| Always-strong quality | 0.7933 |
| Random routing quality, cost | 0.6667, 52.5 |
| Oracle quality, cost | 0.8333, 34.8 |
| Lift over random, logistic regression: TF-IDF / hand-built / embedding | +0.0213 / +0.0232 / +0.0124 |
| Lift over random, kNN: TF-IDF / hand-built / embedding | +0.0259 / +0.0269 / +0.0332 |

On the tested machine, a fresh clone reproduces every number in `results/sample/` exactly; only the runtime, memory, commit and timestamp fields change. On Linux (Debian 13 in Docker on the same Mac, Python 3.14.6, the pinned packages), every run chose the same hyperparameters and every value in the table above came out the same; a few other numbers, mostly the random forest's, moved slightly because floating-point arithmetic differs between platforms.

### Output locations

Everything goes to `results/sample/` (the sample run clears its previous outputs first):

| Path | Contents |
|---|---|
| `summary.md` | The printed summary |
| `metrics_random.csv`, `metrics_lobo.csv` | One row per run: chosen hyperparameters, validation and test scores, lift, cost at the validation-chosen threshold |
| `reference_policies.csv` | Always-cheap, always-strong, random and oracle on each test split |
| `curves/`, `predictions/` | Quality-vs-cost curve and per-prompt scores for each run |
| `figures/` | Quality-vs-cost plot for each feature set (seed 0) |
| `analysis/` | `analysis.md` and the CSV tables behind it |
| `run_info.json` | Git commit, package versions, settings, runtime and peak memory |

## Reproducing the full results

### 1. Data

```bash
python data/download.py
```

This fetches `routerbench_0shot.pkl` from Hugging Face into `data/raw/`, at the pinned dataset revision `784021482c3f320c6619ed4b3bb3b41a21424fcb`, and records its SHA-256 and retrieval time in `data/raw/DOWNLOAD_INFO.json`. Our copy's SHA-256 is `ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d`. Without the file, `python main.py --full` prints this command and exits with an error.

### 2. Embeddings

The embedding feature set needs MiniLM vectors for every prompt, cached in `data/cache/`. Computing them needs three packages that aren't in `requirements.txt`; these are the versions we used:

```bash
python -m pip install sentence-transformers==6.3.0 torch==2.15.0 transformers==5.23.0
python -m src.embed --limit 50       # quick test on the first 50 prompts
python -m src.embed                  # all prompts -> data/cache/ (resumable; downloads MiniLM on first use)
```

Without the cache, `python main.py --full` skips the embedding feature set and says so.

### 3. Two-model experiments

```bash
python main.py --full
```

`results/full/` is committed, so this finds all 720 runs already finished. It checks that each saved run was made with the current settings, then rebuilds the figures, the analysis tables and `summary.md`. If a setting has changed, it stops instead of mixing old and new results.

To recompute everything, write to an empty folder:

```bash
python main.py --full --results-dir <empty folder>
```

That is 6 routers × 3 feature sets × (5 random-split seeds + 7 held-out benchmarks × 5 seeds) = 720 runs. **Measured:** 7,560 s (about 2.1 hours) and 3,668 MB peak memory (`results/full/run_info.json`, entry `main`). `--routers`, `--settings` and `--seeds` run a subset, for example `--routers lr --settings random --seeds 0`.

### 4. Multi-model extension

```bash
python -m src.multimodel --full --routers lr --features tfidf
python -m src.multimodel --full --routers lr --features handbuilt
python -m src.multimodel --full --routers lr --features embedding
python -m src.multimodel --full --routers lr,knn --features tfidf
```

These write to `results/full/multimodel/`. **Measured** (`results/full/multimodel/run_info_*.json`):

| Run | Runtime | Peak memory |
|---|---|---|
| `lr`, tfidf | 31.0 s | 1,056 MB |
| `lr`, handbuilt | 7.5 s | 435 MB |
| `lr`, embedding | 12.4 s | 577 MB |
| `lr,knn`, tfidf | 451.1 s | 2,308 MB |

### 5. Report tables

```bash
python scripts/report_tables.py
```

This writes `results/full/report_tables.md` and `results/full/figures/lobo_lift_*.png` from the saved results. It fits no models.

### 6. Data checks

```bash
python scripts/data_check.py         # raw schema and score checks -> results/full/data_check/
python scripts/data_summary.py       # cleaning counts per step and benchmark -> results/full/data_summary/
python scripts/d2_check.py           # confirms GPT-4/Mixtral on training splits -> results/full/d2_check/
python scripts/truncation_check.py   # prompts longer than MiniLM's 256-token window -> results/full/truncation/ (needs the embedding packages)
```

`results/full/interim/` holds the preliminary baseline from the interim report (`python scripts/interim_baseline.py`); the final results replace it.

### Full-run output locations

`results/full/` has the same files as `results/sample/`, plus `multimodel/`, `report_tables.md` and the data-check folders above.

## Data

- **Source:** RouterBench, Hugging Face dataset `withmartian/routerbench`, file `routerbench_0shot.pkl`, pinned revision `784021482c3f320c6619ed4b3bb3b41a21424fcb`.
- **Cleaning:** 36,497 prompts down to 28,572 in 9 benchmark groups (`results/full/data_summary/cleaning_steps.csv`). Subtasks whose scores aren't 0/1 are dropped, including GSM8K, and so are duplicate prompts.
- **Permissions:** the dataset page lists no license; the RouterBench code repository is MIT. We don't redistribute the full data: `data/raw/` and `data/cache/` are git-ignored.
- **Bundled sample:** `data/sample/` is shared with the course staff's permission (confirmed to the team on 2026-11-29), for this course project only. It has 2,000 rows of the cleaned data, stratified by benchmark group (at least 40 per group, or all of a smaller group), drawn with seed 0, plus their MiniLM embeddings. GSM8K isn't included. `python data/make_sample.py` rebuilds it from the full data; details in [`data/sample/SAMPLE_INFO.md`](data/sample/SAMPLE_INFO.md).

## Repository layout

```
config.py              every seed, path, data decision and hyperparameter
main.py                single entry point (sample run; full run with --full)
report.md              final report
requirements.txt       pinned dependencies
data/download.py       fetches the pinned RouterBench pickle
data/make_sample.py    builds data/sample/
data/sample/           bundled 2,000-prompt sample with embeddings
src/data.py            loading, cleaning, labels (cheap model right or wrong)
src/splits.py          random and leave-one-benchmark-out splits
src/features.py        TF-IDF + SVD, hand-built features, embedding lookup
src/embed.py           frozen MiniLM embeddings, cached to data/cache/
src/routers/           router interface and the six routers
src/experiment.py      runs the experiment matrix: tune on validation, evaluate on test once
src/metrics.py         routing curves, AUC, cost@95%, classifier metrics
src/policies.py        always-cheap, always-strong, random and oracle
src/plots.py           figures
src/summary.py         summary.md and the quality-vs-cost figures
src/analysis.py        analysis tables
src/multimodel.py      multi-model routing extension
src/runinfo.py         commit, versions, runtime and memory records
scripts/               data checks, report tables, interim baseline
results/sample/        outputs of python main.py
results/full/          outputs of the full-data runs
tests/                 unit tests
docs/                  interim report
```
