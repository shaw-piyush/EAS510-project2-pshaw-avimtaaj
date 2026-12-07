# Full results: tables and figures for the report

Built by `python scripts/report_tables.py` from the CSVs in this folder. Two-model matrix: 720 of 720 cells, seeds 0, 1, 2, 3, 4, git commit `557f64e` (`run_info.json`). Multi-model: git commit `ae8b600` (`multimodel/run_info_tfidf_lr-knn.json`).

Cheap model `mistralai/mixtral-8x7b-chat`, strong model `gpt-4-1106-preview`. Hyperparameters chosen on validation curve AUC; every number below is on test. Lift = test curve AUC minus random routing's AUC. mean ± std over seeds; Δ = mean over seeds of (router − LR) on the same seed and feature set.

## Two-model routing, random split (20,000 / 4,286 / 4,286 train / validation / test prompts)

**Table 1a. LR baseline vs comparison routers: test curve AUC, random split**

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr (baseline) | 0.6981 ± 0.0046 | 0.6933 ± 0.0037 | 0.6963 ± 0.0042 |
| knn | 0.7029 ± 0.0049 (Δ +0.0048) | 0.6973 ± 0.0048 (Δ +0.0041) | 0.6985 ± 0.0054 (Δ +0.0021) |
| kmeans | 0.6998 ± 0.0058 (Δ +0.0017) | 0.6919 ± 0.0044 (Δ -0.0014) | 0.7006 ± 0.0045 (Δ +0.0043) |
| hgb | 0.6960 ± 0.0040 (Δ -0.0021) | 0.6957 ± 0.0047 (Δ +0.0024) | 0.6958 ± 0.0050 (Δ -0.0005) |
| rf | 0.6971 ± 0.0046 (Δ -0.0010) | 0.6965 ± 0.0046 (Δ +0.0032) | 0.6952 ± 0.0052 (Δ -0.0012) |
| mlp | 0.6960 ± 0.0050 (Δ -0.0021) | 0.6970 ± 0.0046 (Δ +0.0037) | 0.6970 ± 0.0042 (Δ +0.0007) |

**Table 1b. LR baseline vs comparison routers: lift over random routing, random split**

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr (baseline) | +0.0155 ± 0.0043 | +0.0107 ± 0.0044 | +0.0137 ± 0.0045 |
| knn | +0.0203 ± 0.0040 (Δ +0.0048) | +0.0147 ± 0.0045 (Δ +0.0041) | +0.0158 ± 0.0042 (Δ +0.0021) |
| kmeans | +0.0172 ± 0.0040 (Δ +0.0017) | +0.0093 ± 0.0045 (Δ -0.0014) | +0.0180 ± 0.0024 (Δ +0.0043) |
| hgb | +0.0134 ± 0.0035 (Δ -0.0021) | +0.0131 ± 0.0040 (Δ +0.0024) | +0.0132 ± 0.0042 (Δ -0.0005) |
| rf | +0.0145 ± 0.0040 (Δ -0.0010) | +0.0138 ± 0.0043 (Δ +0.0032) | +0.0125 ± 0.0043 (Δ -0.0012) |
| mlp | +0.0134 ± 0.0052 (Δ -0.0021) | +0.0144 ± 0.0032 (Δ +0.0037) | +0.0144 ± 0.0043 (Δ +0.0007) |

Best by mean validation AUC: `knn` on `tfidf` (0.7097); this is the router used for multi-model routing.

**Table 3. Cost at the validation-chosen threshold (% of always-strong), random split; met = kept 95% of always-strong's quality on test**

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr | 77.4 ± 1.0 (met 1/5) | 79.6 ± 1.8 (met 1/5) | 79.1 ± 1.2 (met 2/5) |
| knn | 77.8 ± 0.9 (met 2/5) | 81.9 ± 2.0 (met 1/5) | 78.0 ± 1.9 (met 2/5) |
| kmeans | 100.0 ± 0.0 (met 5/5) | 80.4 ± 3.5 (met 1/5) | 95.4 ± 10.2 (met 5/5) |
| hgb | 77.5 ± 1.4 (met 2/5) | 78.0 ± 2.4 (met 1/5) | 77.6 ± 2.0 (met 2/5) |
| rf | 77.3 ± 1.8 (met 2/5) | 78.2 ± 2.6 (met 2/5) | 78.9 ± 1.6 (met 2/5) |
| mlp | 76.6 ± 1.8 (met 2/5) | 78.1 ± 2.2 (met 1/5) | 76.9 ± 1.3 (met 2/5) |

**Table 4. Reference policies, random split test sets**

| Policy | Quality | Cost (% of always-strong) |
|---|---|---|
| always-cheap | 0.5486 ± 0.0041 | 5.3 ± 0.1 |
| always-strong | 0.8167 ± 0.0046 | 100.0 ± 0.0 |
| random | 0.6826 ± 0.0041 | 52.7 ± 0.0 |
| oracle | 0.8571 ± 0.0049 | 36.8 ± 1.0 |

## Two-model routing, leave-one-benchmark-out

Held-out benchmarks (test prompts): mmlu (14,037), hellaswag (10,042), arc-challenge (1,470), winogrande (1,267), chinese (766), mbpp (423), bias_detection (284). mean ± std over all 35 runs (7 held-out benchmarks × 5 seeds), each benchmark counting equally; Δ pairs each run with LR's on the same seed and held-out benchmark. The ± shows how much lift moves from one unseen benchmark to another; it is not seed noise.

**Table 2. LR baseline vs comparison routers: lift over random routing, leave-one-benchmark-out**

| Router | tfidf | handbuilt | embedding |
|---|---|---|---|
| lr (baseline) | -0.0075 ± 0.0181 | +0.0036 ± 0.0173 | -0.0071 ± 0.0173 |
| knn | +0.0036 ± 0.0209 (Δ +0.0112) | -0.0084 ± 0.0117 (Δ -0.0120) | -0.0131 ± 0.0275 (Δ -0.0059) |
| kmeans | -0.0025 ± 0.0042 (Δ +0.0050) | +0.0028 ± 0.0170 (Δ -0.0007) | -0.0083 ± 0.0216 (Δ -0.0012) |
| hgb | -0.0070 ± 0.0160 (Δ +0.0005) | -0.0095 ± 0.0215 (Δ -0.0131) | -0.0074 ± 0.0232 (Δ -0.0003) |
| rf | -0.0084 ± 0.0166 (Δ -0.0009) | -0.0050 ± 0.0164 (Δ -0.0086) | -0.0074 ± 0.0213 (Δ -0.0003) |
| mlp | -0.0032 ± 0.0186 (Δ +0.0044) | +0.0068 ± 0.0253 (Δ +0.0032) | -0.0064 ± 0.0216 (Δ +0.0007) |

## Multi-model routing (TF-IDF, candidates on the training cost-quality frontier)

**Table 5. Multi-model routing on test (cost as % of always-strongest). λ = 0 and the λ chosen on validation are fair operating points; rows marked optimistic choose λ by looking at test results.**

| Policy | Quality | Cost (% of always-strongest) |
|---|---|---|
| always-cheapest | 0.2735 ± 0.0081 | 1.77 ± 0.02 |
| always-strongest | 0.8167 ± 0.0046 | 100.00 ± 0.00 |
| oracle | 0.9251 ± 0.0043 | 12.86 ± 0.45 |
| lr router, λ = 0 | 0.8203 ± 0.0046 | 86.88 ± 0.63 |
| lr router, λ chosen on validation (cheapest λ reaching always-strongest quality on validation; λ by seed: 0.015849, 0.025119, 0.025119, 0.01, 0.025119; target met on validation 5/5, on test 4/5) | 0.8193 ± 0.0038 | 80.86 ± 2.77 |
| lr router, highest test quality over the λ sweep (read off the test curve, optimistic) | 0.8208 ± 0.0045 | n/a |
| lr router, cheapest λ reaching always-strongest quality (read off the test curve, optimistic; mean over the 4/5 seeds where some λ reaches it) | ≥ always-strongest | 77.25 ± 1.73 |
| knn router, λ = 0 | 0.8175 ± 0.0047 | 79.66 ± 2.58 |
| knn router, λ chosen on validation (cheapest λ reaching always-strongest quality on validation; λ by seed: 0, 0, 0, 0, 0; target met on validation 1/5, on test 2/5) | 0.8175 ± 0.0047 | 79.66 ± 2.58 |
| knn router, highest test quality over the λ sweep (read off the test curve, optimistic) | 0.8176 ± 0.0049 | n/a |
| knn router, cheapest λ reaching always-strongest quality (read off the test curve, optimistic; mean over the 2/5 seeds where some λ reaches it) | ≥ always-strongest | 76.13 ± 2.83 |

**Table 6. Per-candidate classifiers: test Brier score (lower is better) vs always predicting the training accuracy**

| Router | Candidate model | Test Brier | Constant-guess Brier | Seeds better than constant |
|---|---|---|---|---|
| knn | `WizardLM/WizardLM-13B-V1.2` | 0.2238 ± 0.0019 | 0.2418 ± 0.0007 | 5/5 |
| knn | `gpt-4-1106-preview` | 0.1363 ± 0.0029 | 0.1497 ± 0.0029 | 5/5 |
| knn | `mistralai/mistral-7b-chat` | 0.1867 ± 0.0041 | 0.1987 ± 0.0037 | 5/5 |
| knn | `mistralai/mixtral-8x7b-chat` | 0.2118 ± 0.0035 | 0.2477 ± 0.0004 | 5/5 |
| knn | `zero-one-ai/Yi-34B-Chat` | 0.1862 ± 0.0009 | 0.2192 ± 0.0010 | 5/5 |
| lr | `WizardLM/WizardLM-13B-V1.2` | 0.2229 ± 0.0013 | 0.2418 ± 0.0007 | 5/5 |
| lr | `gpt-4-1106-preview` | 0.1363 ± 0.0024 | 0.1497 ± 0.0029 | 5/5 |
| lr | `mistralai/mistral-7b-chat` | 0.1869 ± 0.0039 | 0.1987 ± 0.0037 | 5/5 |
| lr | `mistralai/mixtral-8x7b-chat` | 0.2107 ± 0.0037 | 0.2477 ± 0.0004 | 5/5 |
| lr | `zero-one-ai/Yi-34B-Chat` | 0.1846 ± 0.0019 | 0.2192 ± 0.0010 | 5/5 |

## Figures (paths relative to `results/full/`) and alt text

- `figures/quality_cost_random_tfidf_seed0.png`: Quality-vs-cost curves on the random split's test set (seed 0) for every router on tfidf features. The x-axis is normalized cost from always-cheap (0) to always-strong (1), the y-axis is mean quality; the always-cheap, always-strong, random and oracle policies are drawn for reference.
- `figures/quality_cost_random_handbuilt_seed0.png`: Quality-vs-cost curves on the random split's test set (seed 0) for every router on handbuilt features. The x-axis is normalized cost from always-cheap (0) to always-strong (1), the y-axis is mean quality; the always-cheap, always-strong, random and oracle policies are drawn for reference.
- `figures/quality_cost_random_embedding_seed0.png`: Quality-vs-cost curves on the random split's test set (seed 0) for every router on embedding features. The x-axis is normalized cost from always-cheap (0) to always-strong (1), the y-axis is mean quality; the always-cheap, always-strong, random and oracle policies are drawn for reference.
- `figures/lobo_lift_tfidf.png`: Grouped bars of test AUC lift over random routing for each held-out benchmark and each router, tfidf features, mean over 5 seeds with standard-deviation error bars; bars below zero mean worse than random routing on that benchmark.
- `figures/lobo_lift_handbuilt.png`: Grouped bars of test AUC lift over random routing for each held-out benchmark and each router, handbuilt features, mean over 5 seeds with standard-deviation error bars; bars below zero mean worse than random routing on that benchmark.
- `figures/lobo_lift_embedding.png`: Grouped bars of test AUC lift over random routing for each held-out benchmark and each router, embedding features, mean over 5 seeds with standard-deviation error bars; bars below zero mean worse than random routing on that benchmark.
- `multimodel/figures/multimodel_tfidf_lr_seed0.png`: Multi-model routing on TF-IDF with the lr classifiers (seed 0): test quality against cost as lambda sweeps from 0 (cost ignored) to 1000 (always the cheapest candidate), with the always-cheapest, always-strongest and oracle policies marked.
- `multimodel/figures/multimodel_tfidf_knn_seed0.png`: Multi-model routing on TF-IDF with the knn classifiers (seed 0): test quality against cost as lambda sweeps from 0 (cost ignored) to 1000 (always the cheapest candidate), with the always-cheapest, always-strongest and oracle policies marked.

Sources: `metrics_random.csv`, `metrics_lobo.csv`, `reference_policies.csv`, `multimodel/policies_tfidf_lr-knn.csv`, `multimodel/brier_tfidf_lr-knn.csv`, `multimodel/selected_tfidf_lr-knn.csv`, `multimodel/curves/`.
