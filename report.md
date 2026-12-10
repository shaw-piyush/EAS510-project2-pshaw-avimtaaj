# EAS 510 Project 2: Final Report

**Features or Models? Classical vs. Neural LLM Routers on RouterBench**<br>
Piyush Ranjan Shaw (50755499), Avimta Ajit Shahane (50745133)<br>
Repo: [github.com/shaw-piyush/EAS510-project2-pshaw-avimtaaj](https://github.com/shaw-piyush/EAS510-project2-pshaw-avimtaaj)

## Abstract

<!-- Sources: lift range, report_tables.md Table 1b; share of perfect lift, analysis.md; 14 of 18, report_tables.md Table 2; 80.86% and 12.86%, report_tables.md Table 5. -->

An LLM router sends each prompt either to a cheap model or to a strong, expensive one, aiming for the best quality per dollar. We ask whether, on RouterBench, the choice of prompt features matters more than the choice of routing model, and whether routers generalize to benchmarks they never saw in training. We route between Mixtral-8x7B and GPT-4 with three feature sets (TF-IDF, hand-built text features and frozen sentence embeddings) and six routers (a logistic regression baseline, kNN, k-means routing, gradient boosting, a random forest and an MLP), on a random split and on leave-one-benchmark-out splits over five seeds, and extend the study to routing among five models. On the random split every router beats random routing, but narrowly: lift in quality-vs-cost AUC ranges from +0.0093 to +0.0203, and the best router, kNN on TF-IDF, captures about a quarter of a perfect classifier's lift. Changing the router or the features moves lift by less than changing the seed. On unseen benchmarks, 14 of 18 combinations fall below random routing. With five models, a trade-off chosen on validation matches GPT-4's quality on 4 of 5 test seeds at 80.9% of its cost, while an oracle needs only 12.9%. The routing signal in prompts is weak and appears to be largely tied to the benchmark.

## 1. Introduction

<!-- Sources for every number are in these comments. CHECK = confirm the claim from the paper, or cut it. -->

Large language models differ widely in price and ability. On our RouterBench test prompts, GPT-4 answers 81.7% correctly and Mixtral-8x7B 54.9%, but answering everything with Mixtral costs only 5.3% of answering everything with GPT-4 (Table 3). Many prompts do not need the stronger model: on 50.8% of them both models are right. An oracle that knew in advance which model would succeed would beat GPT-4's quality (0.857 vs. 0.817) at 36.8% of its cost. An LLM router tries to approximate that oracle by deciding, prompt by prompt, which model should answer.
<!-- Sources: results/full/report_tables.md Table 4 (always-cheap 0.5486 at 5.3%, always-strong 0.8167, oracle 0.8571 at 36.8%);
     results/full/analysis/analysis.md "Hard queries" (both_right 0.508). -->

RouterBench (Hu et al., 2024) makes this measurable offline, because it stores every model's scored answer to every prompt. <!-- CHECK -->
Learned routers have been proposed for exactly this cheap-or-strong choice (Ong et al., 2024), <!-- CHECK -->
but recent work questions whether complex routers beat simple ones (Rethinking Predictive Modeling for LLM Routing, 2025), how robust they are (Kassem et al., 2025) and how far router accuracy can go (Lu et al., 2026). <!-- CHECK: all three -->

We ask two questions. First, does changing the **features** (TF-IDF, hand-built text features, frozen sentence embeddings) change routing quality more than changing the **model** (a logistic regression baseline, kNN, k-means routing, gradient boosting with a random forest check, and an MLP)? Second, do routers **generalize to benchmarks they never saw** in training? We answer both with every feature-router combination, on a random split and on leave-one-benchmark-out splits, over five seeds, and extend the study to routing among five models. This is a replication and extension, not a new algorithm, and we report negative results as we find them.

## 2. Background

RouterBench (Hu et al., 2024) stores over 405k inference outcomes from a set of LLMs. A router is scored by looking up the stored result and cost of the model it picks.

RouteLLM (Ong et al., 2024) routes between a strong and a weak model, with GPT-4 and Mixtral-8x7B as its main pair. Its routers are trained on human preference data, and it reports cost reductions of over 2 times without losing response quality on its benchmarks. This project uses the same model pair but trains on RouterBench's correctness labels.

Rethinking Predictive Modeling for LLM Routing (2025) shows that a well-tuned kNN router matches or beats more complex learned routers, which is why kNN is one of the comparison models. Lu et al. (2026) study 21 routing methods on five benchmarks. Many of them, including kNN-style routers, end up in a narrow accuracy band far below the oracle. They call this the "routing plateau". Kassem et al. (2025) find that routers often choose based on the category of a query, for example sending simple coding and math queries to the strongest model. Both suggest that routers will differ only a little and depend on query type.

All models used here are standard course methods (Géron, 2022). The contribution of this project is a controlled comparison:
- All 18 feature and router combinations use the same splits, seeds, selection rule and metrics.
- Each combination is also tested on held-out benchmarks.
- The gain is split into a between-benchmark part and a within-benchmark part.

## 3. Data

**Source and permissions.** The data come from RouterBench's 0-shot file (`routerbench_0shot.pkl`, Hugging Face dataset `withmartian/routerbench`, revision `784021482c3f320c6619ed4b3bb3b41a21424fcb`; Martian, n.d.). The dataset page lists no license, and the RouterBench code repository is MIT licensed. The full file is not in the repository. `data/download.py` downloads it. The bundled sample in `data/sample/` is shared with the course staff's permission, for this course only (`data/sample/SAMPLE_INFO.md`).

**Observations.** The raw file has 36,497 rows and 37 columns. Each row is one prompt, with the score and cost of each of 11 models (`results/full/data_check/overview.json`). The 86 subtasks map to 13 parent benchmarks, called groups here. No model has a missing score or cost (`model_summary.csv`), and every prompt parsed (`overview.json`).

**Target and features.** The label is y = 1 if Mixtral's answer is correct. Features use the prompt text only, and the benchmark name is never a feature. Multi-turn prompts are joined with the last turn first. This way, when MiniLM cuts a prompt at 256 tokens, it cuts the shared instruction and not the question, except in 136 abstract2title prompts whose question alone is longer than the window (`results/full/truncation/truncation_by_benchmark.csv`).

*Table 1. Cleaning steps (`results/full/data_summary/cleaning_steps.csv`).*

| Step | Rows after | Removed | Why |
|---|---|---|---|
| Raw file | 36,497 | 0 | |
| D1: drop subtasks whose scores are not 0/1 | 28,590 | 7,907 | "Mixtral is correct" is undefined: GSM8K, MT-Bench (3 subtasks), consensus_summary, chinese_idioms |
| D3: drop tiny groups | 28,587 | 3 | test-match has 3 rows |
| D11: drop duplicate prompts within a group | 28,572 | 15 | 9 extra copies, plus 6 rows whose copies had conflicting scores |

D1 is the biggest change. It removes GSM8K, one of the two free-form benchmarks named in the proposal, so MBPP is the only free-form benchmark left. Duplicates are removed before splitting, so the same prompt cannot be in both training and test.

**Sample sizes.** Nine groups remain, and their sizes are very uneven. MMLU has 14,037 prompts (49.1%) and HellaSwag has 10,042 (35.1%), while accounting_audit has only 30 (`group_summary.csv`). Overall, the label is positive for 15,784 of the 28,572 prompts (55.2%).

**Sample versus full data.** `python main.py` runs on the bundled sample. It has 2,000 cleaned prompts, stratified by group with at least 40 per group, and precomputed embeddings (`SAMPLE_INFO.md`). It only checks the pipeline. Every result here uses the full data (`python main.py --full`).

**Limitations and biases.**
- The two largest benchmarks dominate any pooled metric.
- The prompts are benchmark questions, not real user traffic.
- Each model has one stored answer per prompt, so a "wrong" label includes sampling noise.
- 21.4% of prompts exceed MiniLM's 256-token window, including 42.3% of HellaSwag prompts, so their embeddings ignore the end of the prompt (`results/full/truncation/truncation_by_benchmark.csv`).

## 4. Methodology

**Model pair.** GPT-4 (`gpt-4-1106-preview`) is the strong model and Mixtral (`mistralai/mixtral-8x7b-chat`) is the cheap one. On the training rows only, GPT-4 ranks first in all five seeds, and Mixtral costs 5.3–5.4% of GPT-4 (`results/full/d2_check/model_ranking_train.csv`).

**Routers.** Each router gives a score s(x), an estimate of P(Mixtral is correct). A prompt goes to Mixtral if s(x) ≥ t and to GPT-4 otherwise. All routers use scikit-learn (Pedregosa et al., 2011).
- *Baseline: L2 logistic regression,* the simplest linear classifier that outputs probabilities.
- *kNN:* the share of the k nearest training prompts that Mixtral got right.
- *k-means:* the share of Mixtral-correct training prompts in the prompt's cluster.
- *Histogram gradient boosting,* with a random forest to check that a tree result does not depend on one algorithm.
- *MLP* with one or two hidden layers, the neural model.

**Features.**
1. *TF-IDF:* word 1–2 grams (`min_df=2`, sublinear term frequency, at most 50,000 terms), reduced to 256 dimensions with truncated SVD and scaled to unit length.
2. *Hand-built:* 13 counts and flags, such as character count, digit ratio, code symbols, mean word length, an answer-choice flag and a code-keyword flag. Several reveal a benchmark's format.
3. *Embeddings:* frozen, normalized `all-MiniLM-L6-v2` vectors (sentence-transformers, n.d.).

kNN uses cosine distance on TF-IDF and embeddings, and standardized Euclidean distance on the hand-built features.

**Splits.**
- *Random:* 70/15/15 train/validation/test, stratified by group and redrawn for each of 5 seeds (20,000 / 4,286 / 4,286 prompts).
- *Leave-one-benchmark-out:* 7 groups have at least 250 prompts, with Mixtral both right and wrong at least 20 times. Each of them is held out in turn as the whole test set. The rest is split 85/15 into training and validation, so neither one sees the held-out benchmark. This gives 35 runs per combination.

**Selection.** Hyperparameters are chosen by validation curve AUC from the grids in `config.py`. For example, LR's C goes from 10⁻⁵ to 10 and kNN's k from 5 to 1,600. The test split is scored only once.

**Metrics.** Prompts are sorted by score, and for k = 0 to n, the k lowest-scored prompts go to GPT-4. Each k gives one point on a curve. Quality is the mean correctness of the chosen answers, and cost is normalized from 0 (always Mixtral) to 1 (always GPT-4). Prompts with the same score move together.
- *Curve AUC:* the area under this quality-vs-cost curve.
- *Lift:* curve AUC minus random routing's AUC, which is `(Q_cheap + Q_strong) / 2`. Higher is better.
- *Cost@95%:* the cost needed to keep 95% of GPT-4's quality, as a percentage of always-GPT-4's cost. Lower is better. It is reported at a threshold t\* chosen on validation.
- *Classifier metrics:* ROC-AUC, plus precision, recall and F1 at t\*.

On the random split, results are mean ± standard deviation over the 5 seeds. Because the splits are redrawn, the spread includes split luck. On leave-one-benchmark-out, ± is over all 35 runs (7 benchmarks × 5 seeds), so it mainly shows how much lift changes from one held-out benchmark to another.

**Reference policies.** Always-cheap, always-strong, random, and an oracle that uses Mixtral whenever Mixtral is right or both models are wrong.

**Multi-model extension.** The candidates are the models on the training cost-quality frontier. One classifier per candidate estimates P(correct). Each prompt goes to the model with the highest `P_m(x) − λ · c_m / c_strong`, where c is a model's mean training cost. λ is chosen on validation as the cheapest value that reaches always-strongest quality on validation.

**Leakage safeguards.**
- TF-IDF, SVD, scalers, k-means and kNN are fitted inside pipelines on training rows only. Early stopping uses a slice of the training rows.
- Duplicates are removed before splitting, and every split is checked for shared prompt IDs.
- The held-out benchmark never appears in training or validation, and benchmark names are never features.

**Configuration.** All seeds, decisions and grids are in `config.py`. The two-model matrix has 18 combinations × 40 runs = 720 runs. It took 7,560 s with a peak of 3,668 MB on a CPU, at commit `557f64e`, tagged `results-freeze` (`results/full/run_info.json`). The multi-model runs are at commit `ae8b600`.

## 5. Results

All numbers are on held-out test data. Hyperparameters were chosen on validation curve AUC, and lift is test curve AUC minus random routing's AUC, so a positive lift beats random routing. Full tables: [`results/full/report_tables.md`](results/full/report_tables.md).

### 5.1 Two-model routing on the random split

Every router beats random routing on every feature set, but only narrowly (Table 2): lift ranges from +0.0093 (k-means, hand-built) to +0.0203 (kNN, TF-IDF). A perfect classifier would reach +0.0854, so the best router captures about a quarter of what is possible. kNN on TF-IDF, which also had the highest validation AUC (0.7097), is +0.0048 above LR on the same seeds. Gradient boosting, the random forest and the MLP fall slightly below LR on TF-IDF and gain at most +0.0037 on hand-built features. Every difference from LR is about one seed standard deviation (≈ 0.004) or less.

**Table 2. LR baseline vs. comparison routers: test AUC lift over random routing, random split (20,000 / 4,286 / 4,286 train / validation / test prompts). Mean ± std over 5 seeds; Δ = seed-paired difference from LR.**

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

We choose the threshold on validation as the cheapest one that keeps 95% of GPT-4's quality, then apply it to test. Except for k-means on TF-IDF and embeddings, this costs 76.6% to 81.9% of always-GPT-4, against 85.6% for random routing, but the target is met on test on only 1 or 2 of 5 seeds. k-means saves almost nothing: its threshold costs 100.0% of always-GPT-4 on TF-IDF and 95.4% on embeddings. The oracle (Table 3) shows how much room remains.

**Table 3. Reference policies, random split test sets (mean ± std over 5 seeds).**

| Policy | Quality | Cost (% of always-strong) |
|---|---|---|
| Always-cheap (Mixtral-8x7B) | 0.5486 ± 0.0041 | 5.3 ± 0.1 |
| Always-strong (GPT-4) | 0.8167 ± 0.0046 | 100.0 ± 0.0 |
| Random | 0.6826 ± 0.0041 | 52.7 ± 0.0 |
| Oracle | 0.8571 ± 0.0049 | 36.8 ± 1.0 |

*Source: `results/full/report_tables.md` Tables 3 and 4; random routing's 85.6% from `results/full/analysis/analysis.md`.*

### 5.4 Generalization to unseen benchmarks

With the test benchmark left out of training, routing mostly fails (Table 4): 14 of 18 cells fall below random. Only MLP (+0.0068), LR (+0.0036) and k-means (+0.0028) on hand-built features, and kNN on TF-IDF (+0.0036), stay above it. The spread over the 35 runs is larger than every mean, and LR's spread (0.0173 to 0.0181) exceeds every difference from LR, while the typical seed standard deviation is only 0.0019: the result depends mainly on which benchmark is held out (Figure 2). Held-out MMLU, the largest benchmark, averages −0.0109; on Chinese, kNN on TF-IDF gains +0.0505 while LR's lift is −0.0480.

**Table 4. LR baseline vs. comparison routers: test AUC lift over random routing, leave-one-benchmark-out (test prompts: MMLU 14,037, HellaSwag 10,042, ARC-Challenge 1,470, Winogrande 1,267, Chinese 766, MBPP 423, bias detection 284). Mean ± std over 35 runs (7 benchmarks × 5 seeds); Δ paired by seed and benchmark.**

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

Among five models on the training cost-quality frontier (GPT-4, Yi-34B, Mixtral-8x7B, WizardLM-13B, Mistral-7B), the oracle reaches 0.9251 quality at 12.86% of GPT-4's cost (Table 5). All 50 per-model classifiers beat a constant guess in Brier score, but narrowly (Mixtral, LR: 0.2107 vs. 0.2477). Ignoring cost (λ = 0), LR matches GPT-4 (0.8203 vs. 0.8167) at 86.88% of its cost; with λ chosen on validation, cost drops to 80.86% and GPT-4's quality is still met on 4 of 5 test seeds. kNN gains nothing: validation picks λ = 0 on every seed (0.8175 at 79.66%).

**Table 5. Multi-model routing, TF-IDF features, test set. λ = 0 and the validation-chosen λ are fair operating points; optimistic rows pick λ on test.**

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

We compared three feature sets and six routers for choosing between a cheap and a strong LLM on RouterBench. On the random split, every combination beat random routing, but only by a little, and neither the features nor the router mattered more than the random seed. The more complex routers (gradient boosting, the random forest and the MLP) did not reliably beat the logistic regression baseline, and kNN on TF-IDF was best. On benchmarks held out from training, most combinations fell below random routing, and the result depended mainly on which benchmark was held out; hand-built features held up best. Routing among five models showed a far larger possible saving, but our classifiers captured only a small part of it. In practice, a simple router is a reasonable choice when new prompts resemble the training prompts, but its savings should not be expected to carry over to new kinds of tasks. Features that describe how hard a prompt is, rather than which task it comes from, are the most promising next step.

## Contributions and AI Assistance

**Individual contributions** (from the commit history).

- **Piyush Ranjan Shaw:**
  - Data download, data checks and cleaning: `data/download.py`, `src/data.py`, and the `scripts/` checks for data, the model pair and truncation.
  - Splits (`src/splits.py`) and the TF-IDF and hand-built features (`src/features.py`).
  - The logistic regression, kNN and k-means routers.
  - The experiment runner, analysis and summaries (`src/experiment.py`, `src/analysis.py`, `src/summary.py`), `main.py` and the interim baseline.
  - The README, the full runs and the results freeze.
- **Avimta Ajit Shahane:**
  - The routing metrics, reference policies and plots (`src/metrics.py`, `src/policies.py`, `src/plots.py`).
  - The MiniLM embeddings (`src/embed.py`).
  - The bundled sample (`data/make_sample.py`).
  - The gradient boosting, random forest and MLP routers.
  - The multi-model extension (`src/multimodel.py`) and the report tables (`scripts/report_tables.py`).
- **Both:** the scope, the data decisions D1–D11 and this report. [Confirm who drafted the interim update.]

**AI assistance.**

- **Tools.** Claude (Anthropic), used by Piyush through claude.ai and Claude Code. [Avimta: name the tools you used and what they did, or state that you used none.]
- **What it contributed.**
  - Planning documents: the roadmap, the task split and the written specifications for each member's modules.
  - Code for Piyush's modules, drafted and tested in Claude Code against those specifications.
  - Evidence summaries behind the data decisions, and reviews of code and pull requests.
  - A fresh-clone check of the sample run.
  - The first full draft of this report's text, written from the files under `results/`.
  - Claude Code was not allowed to commit or push; both members made every commit themselves.
- **How it was checked.**
  - Every decision was made by the team.
  - The code has a test suite (154 tests pass on a clean install), and every result comes from runs the team executed (`run_info.json` records the commit of each run).
  - Every number in this report was checked against the named file under `results/`.
  - References were checked against their arXiv pages.
  - Both members reviewed and edited the report text. [Edit to describe what you changed.]

## References

1. Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly Media.
2. Hu, Q. J., et al. (2024). RouterBench: A Benchmark for Multi-LLM Routing System. arXiv:2403.12031.
3. Kassem, A. M., Schölkopf, B., & Jin, Z. (2025). How Robust Are Router-LLMs? Analysis of the Fragility of LLM Routing Capabilities. arXiv:2504.07113.
4. Lu, Y., et al. (2026). The Routing Plateau: Understanding the Accuracy Limits of LLM Routers. arXiv:2606.07587.
5. Martian. (n.d.). RouterBench [Dataset]. Hugging Face. https://huggingface.co/datasets/withmartian/routerbench
6. Ong, I., et al. (2024). RouteLLM: Learning to Route LLMs with Preference Data. arXiv:2406.18665.
7. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
8. Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers. (2025). arXiv:2505.12601.
9. sentence-transformers. (n.d.). all-MiniLM-L6-v2 [Model]. Hugging Face. https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
