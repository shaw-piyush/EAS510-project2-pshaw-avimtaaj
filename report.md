# EAS 510 Project 2: Final Report

**Classical vs. Neural LLM Routers on RouterBench**<br>
Piyush Ranjan Shaw (50755499), Avimta Ajit Shahane (50745133)<br>
Repo: [github.com/shaw-piyush/EAS510-project2-pshaw-avimtaaj](https://github.com/shaw-piyush/EAS510-project2-pshaw-avimtaaj)

<!--
Rules for both writers:
- Word target 2,500 to 3,500, not counting References, Appendix, or Contributions and AI Assistance.
- Abstract 150 to 250 words.
- Every number names the file under results/ it comes from (two-model: results/full/, commit 557f64e;
  multi-model: results/full/multimodel/, commit ae8b600).
- Cite only works listed under References.
- Each person edits only their own sections, on their own branch.
-->

## Abstract

<!-- Notes (Avimta): co-written with Piyush; agree the wording with him. Sources: lift range, report_tables.md Table 1b;
     share of perfect lift, analysis.md; 14 of 18, report_tables.md Table 2; 80.86% and 12.86%, report_tables.md Table 5. -->

An LLM router sends each prompt either to a cheap model or to a strong, expensive one, aiming for the best quality per dollar. We ask whether, on RouterBench, the choice of prompt features matters more than the choice of routing model, and whether routers generalize to benchmarks they never saw in training. We route between Mixtral-8x7B and GPT-4 with three feature sets (TF-IDF, hand-built text features and frozen sentence embeddings) and six routers (a logistic regression baseline, kNN, k-means routing, gradient boosting, a random forest and an MLP), on a random split and on leave-one-benchmark-out splits over five seeds, and extend the study to routing among five models. On the random split every router beats random routing, but narrowly: lift in quality-vs-cost AUC ranges from +0.0093 to +0.0203, and the best router, kNN on TF-IDF, captures about a quarter of a perfect classifier's lift. Changing the router or the features moves lift by less than changing the seed. On unseen benchmarks, 14 of 18 combinations fall below random routing. With five models, a trade-off chosen on validation matches GPT-4's quality on 4 of 5 test seeds at 80.9% of its cost, while an oracle needs only 12.9%. The routing signal in prompts is weak and appears to be largely tied to the benchmark.

## 1. Introduction

<!-- Notes (Avimta): sources for every number are in these comments. CHECK = confirm the claim from the paper, or cut it. -->

Large language models differ widely in price and ability. On our RouterBench test prompts, GPT-4 answers 81.7% correctly and Mixtral-8x7B 54.9%, but answering everything with Mixtral costs only 5.3% of answering everything with GPT-4 (Table 2). Many prompts do not need the stronger model: on 50.8% of them both models are right. An oracle that knew in advance which model would succeed would beat GPT-4's quality (0.857 vs. 0.817) at 36.8% of its cost. An LLM router tries to approximate that oracle by deciding, prompt by prompt, which model should answer.
<!-- Sources: results/full/report_tables.md Table 4 (always-cheap 0.5486 at 5.3%, always-strong 0.8167, oracle 0.8571 at 36.8%);
     results/full/analysis/analysis.md "Hard queries" (both_right 0.508). -->

RouterBench (Hu et al., 2024) makes this measurable offline, because it stores every model's scored answer to every prompt. <!-- CHECK -->
Learned routers have been proposed for exactly this cheap-or-strong choice (Ong et al., 2024), <!-- CHECK -->
but recent work questions whether complex routers beat simple ones (Rethinking Predictive Modeling for LLM Routing, 2025), how robust they are (Kassem et al., 2025) and how far router accuracy can go (Lu et al., 2026). <!-- CHECK: all three -->

We ask two questions. First, does changing the **features** (TF-IDF, hand-built text features, frozen sentence embeddings) change routing quality more than changing the **model** (a logistic regression baseline, kNN, k-means routing, gradient boosting with a random forest check, and an MLP)? Second, do routers **generalize to benchmarks they never saw** in training? We answer both with every feature-router combination, on a random split and on leave-one-benchmark-out splits, over five seeds, and extend the study to routing among five models. This is a replication and extension, not a new algorithm, and we report negative results as we find them.

## 2. Background

## 3. Data

## 4. Methodology

## 5. Results

<!-- Notes (Avimta): renumber tables and figures if Piyush's sections add any. -->

All numbers are on held-out test data. Hyperparameters were chosen on validation curve AUC, and lift is test curve AUC minus random routing's AUC, so a positive lift beats random routing. Full tables: [`results/full/report_tables.md`](results/full/report_tables.md).

### 5.1 Two-model routing on the random split

Every router beats random routing on every feature set, but only narrowly (Table 1): lift ranges from +0.0093 (k-means, hand-built) to +0.0203 (kNN, TF-IDF). A perfect classifier would reach +0.0854, so the best router captures about a quarter of what is possible. kNN on TF-IDF, which also had the highest validation AUC (0.7097), is +0.0048 above LR on the same seeds. Gradient boosting, the random forest and the MLP fall slightly below LR on TF-IDF and gain at most +0.0037 on hand-built features. Every difference from LR is about one seed standard deviation (≈ 0.004) or less.

**Table 1. LR baseline vs. comparison routers: test AUC lift over random routing, random split (20,000 / 4,286 / 4,286 train / validation / test prompts). Mean ± std over 5 seeds; Δ = seed-paired difference from LR.**

| Router | TF-IDF | Hand-built | Embedding |
|---|---|---|---|
| LR (baseline) | +0.0155 ± 0.0043 | +0.0107 ± 0.0044 | +0.0137 ± 0.0045 |
| kNN | +0.0203 ± 0.0040 (Δ +0.0048) | +0.0147 ± 0.0045 (Δ +0.0041) | +0.0158 ± 0.0042 (Δ +0.0021) |
| k-means | +0.0172 ± 0.0040 (Δ +0.0017) | +0.0093 ± 0.0045 (Δ −0.0014) | +0.0180 ± 0.0024 (Δ +0.0043) |
| Gradient boosting | +0.0134 ± 0.0035 (Δ −0.0021) | +0.0131 ± 0.0040 (Δ +0.0024) | +0.0132 ± 0.0042 (Δ −0.0005) |
| Random forest | +0.0145 ± 0.0040 (Δ −0.0010) | +0.0138 ± 0.0043 (Δ +0.0032) | +0.0125 ± 0.0043 (Δ −0.0012) |
| MLP | +0.0134 ± 0.0052 (Δ −0.0021) | +0.0144 ± 0.0032 (Δ +0.0037) | +0.0144 ± 0.0043 (Δ +0.0007) |

*Source: `results/full/report_tables.md` Table 1b; perfect classifier from `results/full/analysis/analysis.md`.*

![Quality-vs-cost curves for every router on TF-IDF features, random split test set, seed 0, with always-cheap, always-strong, random and oracle policies for reference.](results/full/figures/quality_cost_random_tfidf_seed0.png)

**Figure 1.** Quality vs. cost, random split, TF-IDF features, seed 0.

### 5.2 Features vs. model

Neither choice clearly matters more. On the random split, the routers' mean lifts span 0.0038 and the feature sets' 0.0030, both below the typical seed standard deviation of 0.0042. On held-out benchmarks both spans roughly double (0.0070 and 0.0067) and are again about equal.

*Source: `results/full/analysis/features_vs_models_summary.csv`.*

### 5.3 Cost at a usable operating point

We choose the threshold on validation as the cheapest one that keeps 95% of GPT-4's quality, then apply it to test. Except for k-means on TF-IDF and embeddings, this costs 76.6% to 81.9% of always-GPT-4, against 85.6% for random routing, but the target is met on test on only 1 or 2 of 5 seeds. k-means saves almost nothing: its threshold costs 100.0% of always-GPT-4 on TF-IDF and 95.4% on embeddings. The oracle (Table 2) shows how much room remains.

**Table 2. Reference policies, random split test sets (mean ± std over 5 seeds).**

| Policy | Quality | Cost (% of always-strong) |
|---|---|---|
| Always-cheap (Mixtral-8x7B) | 0.5486 ± 0.0041 | 5.3 ± 0.1 |
| Always-strong (GPT-4) | 0.8167 ± 0.0046 | 100.0 ± 0.0 |
| Random | 0.6826 ± 0.0041 | 52.7 ± 0.0 |
| Oracle | 0.8571 ± 0.0049 | 36.8 ± 1.0 |

*Source: `results/full/report_tables.md` Tables 3 and 4; random routing's 85.6% from `results/full/analysis/analysis.md`.*

### 5.4 Generalization to unseen benchmarks

With the test benchmark left out of training, routing mostly fails (Table 3): 14 of 18 cells fall below random. Only MLP (+0.0068), LR (+0.0036) and k-means (+0.0028) on hand-built features, and kNN on TF-IDF (+0.0036), stay above it. The spread over the 35 runs is larger than every mean, and LR's spread (0.0173 to 0.0181) exceeds every difference from LR, while the typical seed standard deviation is only 0.0019: the result depends mainly on which benchmark is held out (Figure 2). Held-out MMLU, the largest benchmark, averages −0.0109; on Chinese, kNN on TF-IDF gains +0.0505 while LR loses −0.0480.

**Table 3. LR baseline vs. comparison routers: test AUC lift over random routing, leave-one-benchmark-out (test prompts: MMLU 14,037, HellaSwag 10,042, ARC-Challenge 1,470, Winogrande 1,267, Chinese 766, MBPP 423, bias detection 284). Mean ± std over 35 runs (7 benchmarks × 5 seeds); Δ paired by seed and benchmark.**

| Router | TF-IDF | Hand-built | Embedding |
|---|---|---|---|
| LR (baseline) | −0.0075 ± 0.0181 | +0.0036 ± 0.0173 | −0.0071 ± 0.0173 |
| kNN | +0.0036 ± 0.0209 (Δ +0.0112) | −0.0084 ± 0.0117 (Δ −0.0120) | −0.0131 ± 0.0275 (Δ −0.0059) |
| k-means | −0.0025 ± 0.0042 (Δ +0.0050) | +0.0028 ± 0.0170 (Δ −0.0007) | −0.0083 ± 0.0216 (Δ −0.0012) |
| Gradient boosting | −0.0070 ± 0.0160 (Δ +0.0005) | −0.0095 ± 0.0215 (Δ −0.0131) | −0.0074 ± 0.0232 (Δ −0.0003) |
| Random forest | −0.0084 ± 0.0166 (Δ −0.0009) | −0.0050 ± 0.0164 (Δ −0.0086) | −0.0074 ± 0.0213 (Δ −0.0003) |
| MLP | −0.0032 ± 0.0186 (Δ +0.0044) | +0.0068 ± 0.0253 (Δ +0.0032) | −0.0064 ± 0.0216 (Δ +0.0007) |

*Source: `results/full/report_tables.md` Table 2; `results/full/analysis/features_vs_models_summary.csv`, `lobo_by_benchmark.csv`.*

![Test AUC lift over random routing per held-out benchmark and router, TF-IDF features, mean over 5 seeds with error bars; bars below zero are worse than random.](results/full/figures/lobo_lift_tfidf.png)

**Figure 2.** Lift over random routing per held-out benchmark, TF-IDF features.

### 5.5 Multi-model routing

Among five models on the training cost-quality frontier (GPT-4, Yi-34B, Mixtral-8x7B, WizardLM-13B, Mistral-7B), the oracle reaches 0.9251 quality at 12.86% of GPT-4's cost (Table 4). All 50 per-model classifiers beat a constant guess in Brier score, but narrowly (Mixtral, LR: 0.2107 vs. 0.2477). Ignoring cost (λ = 0), LR matches GPT-4 (0.8203 vs. 0.8167) at 86.88% of its cost; with λ chosen on validation, cost drops to 80.86% and GPT-4's quality is still met on 4 of 5 test seeds. kNN gains nothing: validation picks λ = 0 on every seed (0.8175 at 79.66%).

**Table 4. Multi-model routing, TF-IDF features, test set. λ = 0 and the validation-chosen λ are fair operating points; optimistic rows pick λ on test.**

| Policy | Quality | Cost (% of always-strongest) |
|---|---|---|
| Always-cheapest (Mistral-7B) | 0.2735 ± 0.0081 | 1.77 ± 0.02 |
| Always-strongest (GPT-4) | 0.8167 ± 0.0046 | 100.00 ± 0.00 |
| Oracle | 0.9251 ± 0.0043 | 12.86 ± 0.45 |
| LR, λ = 0 | 0.8203 ± 0.0046 | 86.88 ± 0.63 |
| LR, λ chosen on validation (target met on validation 5/5 seeds, on test 4/5) | 0.8193 ± 0.0038 | 80.86 ± 2.77 |
| LR, cheapest λ reaching GPT-4 quality (optimistic; 4/5 seeds) | ≥ GPT-4 | 77.25 ± 1.73 |
| kNN, λ = 0 | 0.8175 ± 0.0047 | 79.66 ± 2.58 |
| kNN, λ chosen on validation (met on validation 1/5, so λ = 0 on every seed; on test 2/5) | 0.8175 ± 0.0047 | 79.66 ± 2.58 |
| kNN, cheapest λ reaching GPT-4 quality (optimistic; 2/5 seeds) | ≥ GPT-4 | 76.13 ± 2.83 |

*Source: `results/full/report_tables.md` Tables 5 and 6; `results/full/multimodel/`.*

![Test quality against cost for multi-model routing with LR classifiers on TF-IDF, seed 0, as λ sweeps from 0 to 1000, with always-cheapest, always-strongest and oracle marked.](results/full/multimodel/figures/multimodel_tfidf_lr_seed0.png)

**Figure 3.** Multi-model routing, LR classifiers, TF-IDF features, seed 0.

## 6. Discussion

<!-- Notes (Avimta): numbers are sourced in the comments. -->

**Features vs. model.** On RouterBench, the answer to our first question is "neither, much": swapping the router or the features moves lift by less than changing the random seed does. A linear baseline is hard to beat, and the best router, kNN on TF-IDF, is one of the simplest. This agrees with the claim that simple kNN can match complex routers (Rethinking Predictive Modeling for LLM Routing, 2025). <!-- CHECK -->
The ceiling explains why the choice matters little: even the best router captures about a quarter of a perfect classifier's lift.

**What the routers learn.** Two results suggest that much of the signal identifies *which benchmark* a prompt comes from rather than how hard it is. First, lift measured within each benchmark is about half the overall lift (for LR on TF-IDF, +0.0087 vs. +0.0155; for kNN, +0.0093 vs. +0.0203), and k-means on TF-IDF, whose clusters can follow benchmarks, has a negative within-benchmark lift (−0.0022) despite +0.0172 overall. Second, the most important hand-built features are surface style, mean word length and digit ratio, not anything about difficulty. The routers also separate easy from hard prompts poorly: at the validation threshold they send 84.8% of the prompts only GPT-4 answers correctly to GPT-4, but also 55.5% of those both models answer correctly. This reading is our interpretation, not a tested claim.
<!-- Sources: results/full/analysis/analysis.md "Features vs models: Random split" (within-benchmark lift),
     "Permutation importance" (mean_word_len +0.00713, digit_ratio +0.00424; hgb), "Hard queries" (0.848, 0.555). -->

**Generalization.** If routers mostly recognize benchmarks, they should fail on a benchmark they have never seen, and they do: 14 of 18 cells fall below random, and the result depends far more on which benchmark is held out than on the router. Random-split results therefore overstate what a deployed router would achieve on new kinds of prompts, in line with concerns about router robustness (Kassem et al., 2025). <!-- CHECK -->
Hand-built features hold up best, perhaps because length and digit counts carry over between tasks better than vocabulary does.

**Cost and multi-model routing.** A threshold chosen on validation to keep 95% of GPT-4's quality usually lands just short of it on test, so a practitioner should leave a margin. Five-model routing has a much higher oracle, but our classifiers are only slightly better than a constant guess, so the validation-chosen point saves about a fifth of GPT-4's cost rather than the seven-eighths the oracle shows is possible.

**Limitations.** We study one cheap-strong pair, 0-shot prompts only, frozen embeddings without fine-tuning, and seven held-out benchmarks; GSM8K was dropped because its scores are not 0/1. The optimistic multi-model rows choose λ on test and are upper bounds. Future work could add features that describe difficulty rather than task type and test routers on more held-out benchmarks.
<!-- Sources: GSM8K dropped, results/full/analysis/analysis.md "Per benchmark" note (rule D1); 80.86% and 12.86% cost,
     results/full/report_tables.md Table 5. -->

## 7. Conclusion

<!-- Notes (Avimta): co-written with Piyush; agree the wording with him. Every claim here is shown in Sections 5 and 6. -->

We compared three feature sets and six routers for choosing between a cheap and a strong LLM on RouterBench. On the random split, every combination beat random routing, but only by a little, and neither the features nor the router mattered more than the random seed. The more complex routers (gradient boosting, the random forest and the MLP) did not reliably beat the logistic regression baseline, and kNN on TF-IDF was best. On benchmarks held out from training, most combinations fell below random routing, and the result depended mainly on which benchmark was held out; hand-built features held up best. Routing among five models showed a far larger possible saving, but our classifiers captured only a small part of it. In practice, a simple router is a reasonable choice when new prompts resemble the training prompts, but its savings should not be expected to carry over to new kinds of tasks. Features that describe how hard a prompt is, rather than which task it comes from, are the most promising next step.

## References

<!-- Only the six works approved in the PRD. Before submitting, delete any entry that no section cites
     (Géron is listed for Piyush's Methodology; remove it if he doesn't cite it). -->

1. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.
2. Hu, Q. J., et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. arXiv:2403.12031.
3. Kassem, A. M., Schölkopf, B., & Jin, Z. (2025). How Robust Are Router-LLMs? Analysis of the Fragility of LLM Routing Capabilities. arXiv:2504.07113.
4. Lu, Y., et al. (2026). The Routing Plateau: Understanding the Accuracy Limits of LLM Routers. arXiv:2606.07587.
5. Ong, I., et al. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665.
6. Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers. (2025). arXiv:2505.12601.

## Appendix
