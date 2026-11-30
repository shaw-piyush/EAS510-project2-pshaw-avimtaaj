# data/sample: bundled RouterBench sample

Built by `python data/make_sample.py` (decision D10). Used by `python main.py`.

## How the rows were chosen
- Source: the cleaned data from `src.data.load_data()` (28,572 rows after D1, D3 and D11).
- 2,000 rows, stratified by benchmark group: every group gets at least 40 rows (or all of its rows if it has fewer), and the rest are shared out in proportion to group size.
- Random seed: 0 (`config.SAMPLE_SEED`). Rerunning the script gives the identical sample.
- GSM8K (`grade-school-math`) is not included: decision D1 drops it from the whole project because its scores are not 0/1.

## Rows per group

| Group | Rows |
|---|---|
| abstract2title | 52 |
| accounting_audit | 30 |
| arc-challenge | 123 |
| bias_detection | 54 |
| chinese | 82 |
| hellaswag | 626 |
| mbpp | 62 |
| mmlu | 860 |
| winogrande | 111 |

## Files

| File | Contents | Size (MB) |
|---|---|---|
| sample.csv | sample_id, prompt, group, score and cost of each model; no model responses | 1.85 |
| embeddings.npy | float32 sentence-transformers/all-MiniLM-L6-v2 vectors (normalized), row-aligned with sample.csv | 3.07 |
| sample_ids.npy | sample_id of each embedding row | 0.38 |

## Source and license
- RouterBench 0-shot, Hugging Face dataset `withmartian/routerbench`, pinned revision in `config.py`.
- The dataset page lists no license. These rows are shared in this repository with the course staff's permission (confirmed to the team on 2026-11-29), for this course project only.
