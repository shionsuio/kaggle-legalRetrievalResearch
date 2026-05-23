# Stage 1 Recall Pipeline Notes

Current goal: make Stage 1 candidate generation recall-first. Ranking is intentionally out of scope here.

## Current Checkpoint

Validation set: `data/val.csv`

Best recall-first candidate file:

```text
reports/stage1_val_broad_candidates_v3.csv
```

Result:

```text
mean_recall=1.000000
min_recall=1.000000
full_recall_queries=10/10
mean_candidates=412809.80
```

Article-compressed candidate file:

```text
reports/stage1_val_article_compressed_tight_candidates.csv
```

Result:

```text
mean_recall=1.000000
min_recall=1.000000
full_recall_queries=10/10
mean_candidates=410063.00
```

The total candidate count is still dominated by court candidates, not articles.

## Commands

Build broad Stage 1 candidates:

```bash
python3 src/build_stage1_candidates.py \
  --queries data/val.csv \
  --semantic external/legal-ir-semantic-citations-v1/semantic_citations.csv \
  --output reports/stage1_val_broad_candidates_v3.csv \
  --knn-top 80 \
  --cooc-top 120 \
  --family-top 120 \
  --code-top 300 \
  --broad-law \
  --broad-court
```

Evaluate Stage 1 recall:

```bash
python3 src/evaluate_stage1_recall.py \
  --candidates reports/stage1_val_broad_candidates_v3.csv \
  --gold data/val.csv \
  --summary reports/stage1_val_broad_v3_recall_summary.csv \
  --missing reports/stage1_val_broad_v3_missing.csv
```

Compress article candidates only:

```bash
python3 src/compress_stage1_articles.py \
  --input reports/stage1_val_broad_candidates_v3.csv \
  --output reports/stage1_val_article_compressed_tight_candidates.csv \
  --cap ZGB=2300 \
  --cap OR=1400 \
  --cap StPO=1300 \
  --cap StGB=1150 \
  --cap ZPO=900 \
  --cap IVG=400 \
  --cap SchKG=320 \
  --cap BGG=300 \
  --cap IPRG=240 \
  --cap ATSG=180 \
  --cap StBOG=100 \
  --cap BV=90
```

Evaluate compressed candidates:

```bash
python3 src/evaluate_stage1_recall.py \
  --candidates reports/stage1_val_article_compressed_tight_candidates.csv \
  --gold data/val.csv \
  --summary reports/stage1_val_article_compressed_tight_recall_summary.csv \
  --missing reports/stage1_val_article_compressed_tight_missing.csv
```

## What Was Missed By Narrow Stage 1

Report:

```text
reports/stage1_val_narrow_miss_taxonomy.csv
```

Narrow Stage 1 missed:

```text
article    111
BGE         69
docket      33
```

Article misses by code:

```text
StPO     26
ZGB      24
BGG      13
StGB     11
IVG       8
OR        8
ATSG      7
StBOG     4
ZPO       4
BV        3
IPRG      2
SchKG     1
```

BGE misses by series:

```text
BGE III    30
BGE IV     19
BGE V      12
BGE I       8
```

Docket misses by prefix:

```text
1B_    13
7B_     5
6B_     4
4A_     4
8C_     3
5A_     2
9C_     1
2C_     1
```

Main interpretation:

- Article misses are mostly implicit legal-domain citations. 89/111 missed articles did not have the code literal in the query.
- BGE/docket misses are not well solved by raw BM25. They need broad legal-domain expansion first, then downstream compression/ranking.
- Current recall 1.0 is achieved by recall-first expansion, not by precise retrieval. The next work should compress BGE/docket separately.

## Article Compression

Script:

```text
src/compress_stage1_articles.py
```

This only filters `source == broad_code_all`. It leaves BGE/docket sources untouched.

Tight caps currently preserve val recall 1.0:

```text
ZGB=2300
OR=1400
StPO=1300
StGB=1150
ZPO=900
IVG=400
SchKG=320
BGG=300
IPRG=240
ATSG=180
StBOG=100
BV=90
```

Article candidate reduction:

```text
article mean unique: 9074.0 -> 6327.2
broad_code_all rows: 88958 -> 61158
```

Report:

```text
reports/stage1_article_compression_by_code.csv
```

Important risk:

- `ZGB`, `StPO`, and `StGB` have deep gold ranks and should not be cut aggressively.
- `OR`, `BV`, `SchKG`, and `IPRG` can be cut much more aggressively on val.

## Next Step

Do not compress all sources at once.

Recommended order:

1. Keep current article compression.
2. Analyze and compress `broad_bge_roman`.
3. Analyze and compress `broad_court_prefix`.
4. Re-evaluate full Stage 1 recall after each source-specific compression.

