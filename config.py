"""Every seed, path, decision value and hyperparameter for the project.

Nothing else in the repo should hard-code a seed, a path or a grid; import it
from here. That way a run is fully described by this file plus the code, and
`run_info.json` can snapshot it.

Decisions D1-D11 (PRD Section 6.3) were decided on 2026-11-22: D1-D3, D11
and the prompt format from the data check evidence, D4-D9 as the PRD
defaults. D10 (the sample) waits on the TA. A `TODO(D#)` marks anything
still to be confirmed.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------
# Five seeds so every metric can be reported as mean and std over redrawn
# splits; the spread across seeds is the yardstick for "is this difference
# real?" in the features-vs-models analysis.
SEEDS = [0, 1, 2, 3, 4]

# --------------------------------------------------------------------------
# Dataset (PRD 6.1, 7.2)
# --------------------------------------------------------------------------
DATASET_REPO = "withmartian/routerbench"
DATASET_FILE = "routerbench_0shot.pkl"  # 0-shot only; the 5-shot file is out of scope
# Hugging Face commit sha of the dataset repo. Pinning it means every later
# download fetches the exact same file. Taken from data/raw/DOWNLOAD_INFO.json
# after the first real download on 2026-11-17 (the pickle's SHA-256 is there).
DATASET_REVISION = "784021482c3f320c6619ed4b3bb3b41a21424fcb"

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"          # gitignored: the official pickle
CACHE_DIR = DATA_DIR / "cache"      # gitignored: full-data embeddings
SAMPLE_DIR = DATA_DIR / "sample"    # built by Avimta's data/make_sample.py

RAW_PICKLE = RAW_DIR / DATASET_FILE
DOWNLOAD_INFO = RAW_DIR / "DOWNLOAD_INFO.json"

SAMPLE_CSV = SAMPLE_DIR / "sample.csv"
SAMPLE_EMBEDDINGS = SAMPLE_DIR / "embeddings.npy"
SAMPLE_IDS = SAMPLE_DIR / "sample_ids.npy"

EMB_CACHE = CACHE_DIR / "emb_minilm.npy"
EMB_IDS = CACHE_DIR / "emb_ids.npy"

RESULTS_DIR = ROOT / "results"
RESULTS_SAMPLE = RESULTS_DIR / "sample"
RESULTS_FULL = RESULTS_DIR / "full"
RESULTS_INTERIM = RESULTS_FULL / "interim"      # preliminary results only
DATA_CHECK_DIR = RESULTS_FULL / "data_check"
# scripts/truncation_check.py. Kept out of data_check/, which holds only what
# scripts/data_check.py writes, so that folder can be rebuilt and compared
# file for file.
TRUNCATION_DIR = RESULTS_FULL / "truncation"
D2_CHECK_DIR = RESULTS_FULL / "d2_check"   # scripts/d2_check.py
# scripts/data_summary.py: row counts of the cleaned data, so the report's
# numbers about it (rows, groups, cheap model's accuracy) trace to a file.
DATA_SUMMARY_DIR = RESULTS_FULL / "data_summary"

# --------------------------------------------------------------------------
# D1-D3, D11 and prompt format: data decisions (decided 2026-11-22 from the
# data check evidence in results/full/data_check/). src/data.py applies them.
# --------------------------------------------------------------------------
# D2: the cheap/strong pair. GPT-4 has the highest mean score; Mixtral is a
# low-cost model with a large gap (model_summary.csv: mean scores on the
# 0/1 benchmarks 0.816 vs 0.552; mean cost over all rows 4.1% of GPT-4's),
# and it's the strong/weak
# pair RouteLLM used (Ong et al., arXiv:2406.18665). Those means are over
# the whole dataset, so scripts/d2_check.py re-checked them on the training
# split only (PRD 0.4): GPT-4 ranks first in all 5 seeds, Mixtral trails by
# 0.260-0.265 and costs 5.3-5.4% of GPT-4 on the rows src/data.py keeps
# (results/full/d2_check/model_ranking_train.csv).
STRONG_MODEL = "gpt-4-1106-preview"
CHEAP_MODEL = "mistralai/mixtral-8x7b-chat"

# D3: each raw `eval_name` subtask maps to a parent benchmark ("group") by
# prefix, matched case-insensitively (e.g. "Chinese_character_riddles"); a
# subtask that matches no prefix is its own group. This is the mapping in
# candidate_group_counts.csv: 86 subtasks -> 13 groups. Groups drive
# stratification and held-out-benchmark splits; never a feature (PRD 0.4).
GROUP_PREFIXES = [
    ("mmlu-", "mmlu"),
    ("mtbench", "mtbench"),
    ("chinese", "chinese"),
]

# D1: subtasks dropped because their scores aren't 0/1, so "the cheap model
# is correct" is undefined for them (score_binary_by_eval.csv: every model
# has fractional scores on exactly these six). 7,907 of 36,497 rows. Losing
# GSM8K is flagged to the instructor; MBPP stays as the only free-form
# benchmark.
EXCLUDED_EVAL_NAMES = [
    "chinese_idioms",
    "consensus_summary",
    "grade-school-math",
    "mtbench",
    "mtbench-math",
    "mtbench-reference",
]

# D3: whole groups dropped. test-match has 3 rows: too few to split 70/15/15
# and too few to mean anything as a benchmark.
EXCLUDED_GROUPS = ["test-match"]

# D3: a group is held out on its own (leave-one-benchmark-out) only if it is
# big enough for the test metrics to mean something: at least 250 rows, and
# the cheap model both right and wrong at least 20 times, so ROC AUC and the
# routing curve aren't decided by a handful of prompts. Smaller groups stay
# in training for every split; they're just never the held-out test set.
HELDOUT_MIN_ROWS = 250
HELDOUT_MIN_CHEAP_RIGHT = 20
HELDOUT_MIN_CHEAP_WRONG = 20

# Prompt format. Prompts are stored as str(list_of_turns). We join the turns
# into one text, LAST turn first. In two-turn prompts the first turn is
# often a fixed instruction shared by every row of the benchmark
# (prompt_format.csv: 12 subtasks) and the last turn is the actual question,
# so putting the question first means MiniLM's 256-token truncation (D7)
# cuts the shared instruction, not the question. One rule for every
# feature set (TF-IDF, hand-built, embeddings).
PROMPT_TURN_ORDER = "last_first"   # or "in_order"
PROMPT_TURN_SEPARATOR = "\n\n"     # a blank line, so turns read as paragraphs

# D11: duplicates are found on the final joined text within a group, before
# splitting, so the same prompt can't land in both train and test. Keep the
# first copy (pickle order). If the copies' scores disagree for any model,
# drop every copy: keeping one would be an arbitrary choice of label.
DEDUPE_WITHIN_GROUP = True
DROP_CONFLICTING_DUPLICATES = True

# --------------------------------------------------------------------------
# D4: splits (PRD default, decided 2026-11-22)
# --------------------------------------------------------------------------
# Random setting: 70/15/15 train/val/test, stratified by group, redrawn per seed.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
# Leave-one-benchmark-out: the held-out group is the whole test set; the
# remaining groups are split 85/15 train/val, so validation never sees the
# held-out benchmark.
LOBO_TRAIN_FRAC = 0.85
LOBO_VAL_FRAC = 0.15

SETTINGS = ["random", "lobo"]

# --------------------------------------------------------------------------
# D5-D7: features
# --------------------------------------------------------------------------
FEATURE_SETS = ["tfidf", "handbuilt", "embedding"]

# D5 (PRD default, decided 2026-11-22). Word 1-2 grams catch short
# phrases like "which of"; min_df=2 drops one-off tokens that can't
# generalize; sublinear_tf damps very long prompts.
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
    "max_features": 50000,
}
# SVD size differs by profile (see SAMPLE / FULL below): the sample has too
# few rows to support 256 components.

# D6 (PRD default, decided 2026-11-22): the 13 hand-built features.
# Several of these reveal a benchmark's format (e.g. answer choices for MMLU,
# code keywords for MBPP); the report must say so.
HANDBUILT_FEATURES = [
    "n_chars",
    "n_words",
    "n_lines",
    "n_digits",
    "digit_ratio",
    "n_code_symbols",
    "code_symbol_ratio",
    "n_question_marks",
    "has_answer_choices",   # a line starting "A.", "A)" or "(A)"
    "n_math_symbols",
    "uppercase_ratio",
    "mean_word_len",
    "has_code_keyword",     # whole-word match on CODE_KEYWORDS
]
CODE_SYMBOLS = "{}[]();=<>_#"
MATH_SYMBOLS = "+-*/^%$"
CODE_KEYWORDS = ("def", "return", "import", "class", "for", "while")

# D7 (PRD default, decided 2026-11-22). Frozen embeddings only, no
# fine-tuning (scope). Normalized so cosine similarity is a dot product.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_NORMALIZE = True
# MiniLM reads at most 256 tokens (its max_seq_length) and drops the rest.
# scripts/truncation_check.py checks this against the downloaded model.
EMBEDDING_MAX_TOKENS = 256

# --------------------------------------------------------------------------
# D8: operating point (PRD default, decided 2026-11-22)
# --------------------------------------------------------------------------
# Cost needed to reach 95% of always-strong quality, read off the test curve
# and also at the threshold chosen on validation.
TARGET_QUALITY_FRAC = 0.95

# --------------------------------------------------------------------------
# D9: hyperparameter grids, selected by validation curve AUC (PRD default,
# decided 2026-11-22)
# --------------------------------------------------------------------------
# FULL grids for Piyush's routers start from the PRD 7.6 values. Avimta
# fills in hgb / rf / mlp.
#
# kNN and k-means widened on 2026-11-25 (Piyush's decision). With the PRD
# grids, kNN picked the largest value (100 neighbours) on every feature set,
# and k-means picked the smallest or the largest cluster count, so the best
# setting could lie outside the grid. A validation-only check (seeds 0 and
# 1, all feature sets, test never scored) found kNN peaking at 400-800
# neighbours and falling by 1,600, and k-means' best count anywhere from 2
# to 200. The widened grids put those peaks inside the range. Grids are
# still selected on validation only; the test split is touched once.
#
# LR's C widened downwards on 2026-12-03 (Piyush's decision). With the PRD
# grid (0.01 to 10), the full run picked an edge value in 112 of 120 LR
# cells. A validation-only check (all 40 splits of the full run, all feature
# sets, test never scored) found TF-IDF and embeddings doing best with much
# stronger regularization: validation lift peaks near C = 1e-4 and falls
# again by 1e-5. Hand-built features are flat from C = 1 to 1000, so the top
# stays at 10. The wider grid puts the TF-IDF/embedding peak inside the range.
GRIDS_FULL = {
    "lr": {"C": [1e-5, 1e-4, 1e-3, 0.01, 0.1, 1, 10], "max_iter": [2000]},
    "knn": {"n_neighbors": [5, 15, 50, 100, 200, 400, 800, 1600],
            "weights": ["uniform", "distance"]},
    "kmeans": {"n_clusters": [2, 3, 5, 10, 25, 50, 100, 200], "n_init": [10]},
    # Avimta, PRD 8.5 starting values. max_iter is only a cap: early stopping
    # (on a slice of the training rows) picks the number of trees.
    "hgb": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31],
            "max_iter": [300], "early_stopping": [True]},
    "rf": {"n_estimators": [300], "max_depth": [None, 20], "min_samples_leaf": [1, 5],
           "n_jobs": [-1]},
    # max_iter is a cap; early stopping on a slice of TRAIN picks the epochs.
    "mlp": {"hidden_layer_sizes": [(128,), (256, 128)], "alpha": [1e-4, 1e-3, 1e-2],
            "early_stopping": [True], "max_iter": [200]},
}

# SAMPLE grids: one or two values per setting so `python main.py` stays well
# under 5 minutes. Proposed by Claude Code; Piyush to confirm.
GRIDS_SAMPLE = {
    "lr": {"C": [0.1, 1], "max_iter": [2000]},
    "knn": {"n_neighbors": [15, 50], "weights": ["distance"]},
    "kmeans": {"n_clusters": [10, 25], "n_init": [10]},
    # Avimta: one grid point each (the first PRD 8.5 values) to keep the
    # sample run fast.
    "hgb": {"learning_rate": [0.05], "max_leaf_nodes": [15],
            "max_iter": [300], "early_stopping": [True]},
    "rf": {"n_estimators": [300], "max_depth": [None], "min_samples_leaf": [1],
           "n_jobs": [-1]},
    "mlp": {"hidden_layer_sizes": [(128,)], "alpha": [1e-4],
            "early_stopping": [True], "max_iter": [200]},
}

SELECTION_METRIC = "val_curve_auc"

# Permutation importance of the hand-built features (src/analysis.py, PRD
# Dec 2): shuffles per feature on the validation set. Five keeps the cost
# small (13 features x 5 shuffles per seed) while averaging out one unlucky
# shuffle; the spread over the five seeds is reported beside the mean.
IMPORTANCE_REPEATS = 5

# Fixed router settings per feature set (PRD 7.4-7.5). Not tuned: they follow
# from what the features are. src/experiment.py adds them to every grid point.
# - kNN on TF-IDF and embeddings: cosine distance. Both are unit-length
#   vectors (TF-IDF ends in a Normalizer, embeddings are normalized), so the
#   direction carries the meaning. Search is brute force, because sklearn's
#   tree indexes don't support cosine.
# - kNN and k-means on the 13 hand-built features: standardize first, so a
#   count in the thousands (n_chars) doesn't drown out a 0/1 flag; then
#   Euclidean distance. TF-IDF and embeddings are clustered as they are.
ROUTER_FEATURE_PARAMS = {
    "knn": {
        "tfidf": {"metric": "cosine", "scale": False},
        "embedding": {"metric": "cosine", "scale": False},
        "handbuilt": {"metric": "euclidean", "scale": True},
    },
    "kmeans": {
        "tfidf": {"scale": False},
        "embedding": {"scale": False},
        "handbuilt": {"scale": True},
    },
}

# --------------------------------------------------------------------------
# Run profiles
# --------------------------------------------------------------------------
SAMPLE_TIME_LIMIT_S = 300  # the brief's 5-minute limit for `python main.py`

SAMPLE = {
    "name": "sample",
    "seeds": SEEDS[:1],
    "svd_components": 128,
    "grids": GRIDS_SAMPLE,
    "results_dir": RESULTS_SAMPLE,
}

FULL = {
    "name": "full",
    "seeds": SEEDS,
    "svd_components": 256,
    "grids": GRIDS_FULL,
    "results_dir": RESULTS_FULL,
}

# === Avimta: settings ===
# Embedding run (src/embed.py, PRD 8.2).
# Batch size 64 is the PRD's starting value: large enough to keep the CPU
# busy, small enough to stay well inside 8 GB RAM with MiniLM.
EMBED_BATCH_SIZE = 64
# Prompts per saved chunk. Each chunk is written to disk as soon as it is
# done, so an interrupted overnight run resumes from the last finished chunk
# instead of starting again.
EMBED_CHUNK_SIZE = 2000
EMB_CHUNK_DIR = CACHE_DIR / "emb_chunks"

# Bundled sample (data/make_sample.py, D10, PRD 8.3).
# 2,000 rows: the top of D10's 1,500-2,000 range, so the small groups keep
# enough rows to split 70/15/15, while `python main.py` stays fast.
SAMPLE_N_ROWS = 2000
# Every group gets at least this many rows (or all of it, if smaller), then
# the rest is shared out in proportion to group size. Purely proportional
# sampling would give accounting_audit (30 rows) about 2 rows, too few to
# appear in train, validation AND test. 40 leaves a group about 6 rows in
# each of validation and test.
SAMPLE_MIN_PER_GROUP = 40
SAMPLE_SEED = SEEDS[0]
SAMPLE_INFO = SAMPLE_DIR / "SAMPLE_INFO.md"

# Multi-model routing (src/multimodel.py, PRD 8.6).
# lambda trades probability of being right against relative cost. 0 means
# "ignore cost". The log grid runs to 1,000 because cheap models' relative
# costs can differ by under 1% of the strongest model's cost, and lambda
# must be large enough for those small gaps to outweigh a probability
# difference, or the curve never reaches the cheapest end.
# 10^-3 to 10^3 in 31 steps (5 per factor of 10), written without numpy
# so config.py keeps its plain-Python imports.
MULTIMODEL_LAMBDAS = [0.0] + [round(10 ** (-3 + i / 5), 6) for i in range(31)]
# One lambda per seed is chosen on VALIDATION: the cheapest point of the
# validation sweep whose quality is at least this fraction of the strongest
# candidate's validation quality. 1.0 = "as good as always-strongest", the
# question the multi-model table asks. Choosing it on test would be optimistic
# (Piyush's review of PR #12).
MULTIMODEL_TARGET = 1.0
# === end Avimta ===
