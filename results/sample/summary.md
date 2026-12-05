# SAMPLE run: pipeline check on the bundled sample

**Not the report's results.** 2,000 prompts from `data/sample/`, 1 seed (0), and the SAMPLE grids (one or two values per setting). This run shows the whole workflow working end to end; the report's numbers come from `python main.py --full` (`results/full/`).

Cheap model `mistralai/mixtral-8x7b-chat`, strong model `gpt-4-1106-preview`. Hyperparameters are chosen on validation curve AUC; every number below is measured on the test split. Lift = test curve AUC minus random routing's AUC (above 0 beats random). Cost is the share of always-strong's cost when the threshold chosen on validation is applied to test, and whether that kept 95% of always-strong's quality.

## Random split (1,400 / 300 / 300 train / validation / test prompts)

Lift over random routing:

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr | +0.0213 | +0.0232 | +0.0124 |
| knn | +0.0259 | +0.0269 | +0.0332 |
| kmeans | +0.0274 | +0.0188 | +0.0264 |
| hgb | +0.0238 | +0.0241 | +0.0259 |
| rf | +0.0255 | +0.0219 | +0.0262 |
| mlp | +0.0194 | +0.0182 | +0.0177 |

Cost at the validation-chosen threshold (% of always-strong):

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr | 82.4 (met) | 87.6 (met) | 81.5 (missed) |
| knn | 81.5 (met) | 82.1 (met) | 80.3 (met) |
| kmeans | 78.4 (met) | 88.2 (met) | 87.8 (met) |
| hgb | 75.5 (missed) | 80.8 (met) | 78.3 (missed) |
| rf | 82.9 (met) | 74.7 (met) | 80.8 (met) |
| mlp | 74.2 (met) | 82.9 (met) | 74.1 (missed) |

Reference policies on the same test split:

| Policy | Quality | Cost (% of always-strong) |
|---|---|---|
| always-cheap | 0.5400 | 4.9 |
| always-strong | 0.7933 | 100.0 |
| random | 0.6667 | 52.5 |
| oracle | 0.8333 | 34.8 |

## Leave-one-benchmark-out (lr)

Each row holds out one benchmark as the whole test set: mmlu (860), hellaswag (626) prompts. Only benchmarks with at least 250 prompts and 20 each of cheap-right and cheap-wrong are held out (D3).

Lift over random routing, per held-out benchmark:

| Held out | tfidf | handbuilt | embedding |
|---|---|---|---|
| mmlu | -0.0228 | -0.0000 | +0.0038 |
| hellaswag | -0.0115 | +0.0030 | +0.0057 |

Runtime 11 s, peak memory 350 MB, git commit `fd975556c938b85ab34a060954b28e4281460797`.
Source: `metrics_random.csv`, `metrics_lobo.csv` and `reference_policies.csv` in this folder; figures in `figures/`; analysis tables in `analysis/analysis.md`.
