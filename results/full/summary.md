# FULL run

28,572 prompts, 5 seeds (0, 1, 2, 3, 4), FULL grids.

Cheap model `mistralai/mixtral-8x7b-chat`, strong model `gpt-4-1106-preview`. Hyperparameters are chosen on validation curve AUC; every number below is measured on the test split. Lift = test curve AUC minus random routing's AUC (above 0 beats random). Cost is the share of always-strong's cost when the threshold chosen on validation is applied to test, and whether that kept 95% of always-strong's quality.

## Random split (20,000 / 4,286 / 4,286 train / validation / test prompts)

Lift over random routing:

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr | +0.0155 ± 0.0043 | +0.0107 ± 0.0044 | +0.0137 ± 0.0045 |
| knn | +0.0203 ± 0.0040 | +0.0147 ± 0.0045 | +0.0158 ± 0.0042 |
| kmeans | +0.0172 ± 0.0040 | +0.0093 ± 0.0045 | +0.0180 ± 0.0024 |
| hgb | +0.0134 ± 0.0035 | +0.0131 ± 0.0040 | +0.0132 ± 0.0042 |
| rf | +0.0145 ± 0.0040 | +0.0138 ± 0.0043 | +0.0125 ± 0.0043 |
| mlp | +0.0134 ± 0.0052 | +0.0144 ± 0.0032 | +0.0144 ± 0.0043 |

Cost at the validation-chosen threshold (% of always-strong):

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr | 77.4 ± 1.0 (met 1/5) | 79.6 ± 1.8 (met 1/5) | 79.1 ± 1.2 (met 2/5) |
| knn | 77.8 ± 0.9 (met 2/5) | 81.9 ± 2.0 (met 1/5) | 78.0 ± 1.9 (met 2/5) |
| kmeans | 100.0 ± 0.0 (met 5/5) | 80.4 ± 3.5 (met 1/5) | 95.4 ± 10.2 (met 5/5) |
| hgb | 77.5 ± 1.4 (met 2/5) | 78.0 ± 2.4 (met 1/5) | 77.6 ± 2.0 (met 2/5) |
| rf | 77.3 ± 1.8 (met 2/5) | 78.2 ± 2.6 (met 2/5) | 78.9 ± 1.6 (met 2/5) |
| mlp | 76.6 ± 1.8 (met 2/5) | 78.1 ± 2.2 (met 1/5) | 76.9 ± 1.3 (met 2/5) |

Reference policies on the same test split:

| Policy | Quality | Cost (% of always-strong) |
|---|---|---|
| always-cheap | 0.5486 ± 0.0041 | 5.3 ± 0.1 |
| always-strong | 0.8167 ± 0.0046 | 100.0 ± 0.0 |
| random | 0.6826 ± 0.0041 | 52.7 ± 0.0 |
| oracle | 0.8571 ± 0.0049 | 36.8 ± 1.0 |

## Leave-one-benchmark-out (lr, knn, kmeans, hgb, rf, mlp)

Each row holds out one benchmark as the whole test set: mmlu (14,037), hellaswag (10,042), arc-challenge (1,470), winogrande (1,267), chinese (766), mbpp (423), bias_detection (284) prompts. Only benchmarks with at least 250 prompts and 20 each of cheap-right and cheap-wrong are held out (D3).

Lift over random routing, per router (over held-out benchmarks and seeds):

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr | -0.0075 ± 0.0181 | +0.0036 ± 0.0173 | -0.0071 ± 0.0173 |
| knn | +0.0036 ± 0.0209 | -0.0084 ± 0.0117 | -0.0131 ± 0.0275 |
| kmeans | -0.0025 ± 0.0042 | +0.0028 ± 0.0170 | -0.0083 ± 0.0216 |
| hgb | -0.0070 ± 0.0160 | -0.0095 ± 0.0215 | -0.0074 ± 0.0232 |
| rf | -0.0084 ± 0.0166 | -0.0050 ± 0.0164 | -0.0074 ± 0.0213 |
| mlp | -0.0032 ± 0.0186 | +0.0068 ± 0.0253 | -0.0064 ± 0.0216 |

Lift over random routing, per held-out benchmark (over routers and seeds):

| Held out | tfidf | handbuilt | embedding |
|---|---|---|---|
| mmlu | -0.0127 ± 0.0048 | -0.0077 ± 0.0096 | -0.0122 ± 0.0046 |
| hellaswag | +0.0017 ± 0.0014 | -0.0020 ± 0.0015 | +0.0037 ± 0.0018 |
| arc-challenge | +0.0032 ± 0.0031 | +0.0041 ± 0.0013 | +0.0068 ± 0.0029 |
| winogrande | +0.0014 ± 0.0032 | -0.0023 ± 0.0064 | +0.0002 ± 0.0031 |
| chinese | -0.0176 ± 0.0398 | +0.0030 ± 0.0497 | -0.0566 ± 0.0196 |
| mbpp | -0.0005 ± 0.0031 | -0.0038 ± 0.0041 | +0.0003 ± 0.0056 |
| bias_detection | -0.0047 ± 0.0050 | -0.0028 ± 0.0049 | -0.0002 ± 0.0064 |

Runtime 7560 s, peak memory 3668 MB, git commit `557f64ef39597caeb87ed252793a52c26726969e`.
Source: `metrics_random.csv`, `metrics_lobo.csv` and `reference_policies.csv` in this folder; figures in `figures/`; analysis tables in `analysis/analysis.md`.
