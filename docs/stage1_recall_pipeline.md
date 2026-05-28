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

## Court Compression Checkpoint

Script:

```text
src/compress_stage1_courts.py
```

Input used:

```text
reports/stage1_val_article_compressed_tight_candidates.csv
```

Profiles tested:

```text
lean         -> reports/stage1_val_articles_courts_lean.csv
conservative -> reports/stage1_val_articles_courts_conservative.csv
balanced     -> reports/stage1_val_articles_courts_balanced.csv
aggressive   -> reports/stage1_val_articles_courts_aggressive.csv
```

Results:

```text
profile       mean_candidates  mean_recall  min_recall  full_recall_queries
full          412809.80        1.000000     1.000000    10/10
article       410063.00        1.000000     1.000000    10/10
conservative  284299.30        1.000000     1.000000    10/10
lean          277331.30        1.000000     1.000000    10/10
balanced      221730.80        0.854285     0.760000     1/10
aggressive    147050.30        0.761695     0.600000     1/10
```

Current recommendation:

- Use `lean` as the next pipeline baseline.
- It removes about 33% of total candidates while preserving val recall 1.0.
- `lean` is currently just `conservative` with `BGE II` reduced to 5000. Val has no `BGE II` gold, so this is the safest observed extra reduction.
- `conservative` remains the safer fallback if public data contains many `BGE II` citations.
- `balanced` removes more, but the recall loss is too large for a first ranking-stage handoff.

Lean command:

```bash
python3 src/compress_stage1_courts.py \
  --input reports/stage1_val_article_compressed_tight_candidates.csv \
  --output reports/stage1_val_articles_courts_lean.csv \
  --profile lean
```

Evaluate lean:

```bash
python3 src/evaluate_stage1_recall.py \
  --candidates reports/stage1_val_articles_courts_lean.csv \
  --gold data/val.csv \
  --summary reports/stage1_val_articles_courts_lean_recall.csv \
  --missing reports/stage1_val_articles_courts_lean_missing.csv
```

Important finding:

- Naive rank caps are weak for docket candidates.
- `balanced` misses 39 gold citations: 26 BGE and 13 docket.
- `aggressive` misses 64 gold citations: 42 BGE and 22 docket.
- The main lost families are `BGE III`, `BGE IV`, `6B_`, `4A_`, and `1B_`.
- Splitting the effect:
  - Conservative BGE + balanced docket: mean recall 0.955940, mean candidates 223714.50.
  - Balanced BGE + conservative docket: mean recall 0.898345, mean candidates 270684.60.
  - Therefore BGE compression is currently riskier than docket compression.

This means the next reduction should not be a lower cap. It needs a better within-family ranking signal:

- query/legal-domain match
- cited article overlap
- BGE base frequency
- docket year/prefix priors
- BM25/lexical score against court text, but only inside the already-inferred family

## Ranking Checkpoint

Script:

```text
src/rank_stage1_candidates.py
```

Input:

```text
reports/stage1_val_articles_courts_lean.csv
reports/stage1_val_bm25_candidates.csv
```

Outputs tested:

```text
reports/val_rank_lean_v2_top13.csv
reports/val_rank_lean_v2_scores.csv
```

Current deterministic ranker features:

- source-specific rank and score
- source count per citation
- citation type
- train exact/base/article priors
- optional BM25 candidate rows

Validation result at top 13:

```text
macro_f1=0.061931
macro_precision=0.092308
macro_recall=0.049117
pred_count_mean=13.000
gold_count_mean=25.100
```

Top-k sweep using the same ranking:

```text
k=   13 f1=0.0619 precision=0.0923 recall=0.0491 tp_mean=1.20
k=   20 f1=0.0571 precision=0.0650 recall=0.0544 tp_mean=1.30
k=   50 f1=0.0369 precision=0.0280 recall=0.0596 tp_mean=1.40
k=  100 f1=0.0272 precision=0.0170 recall=0.0760 tp_mean=1.70
k=  500 f1=0.0076 precision=0.0040 recall=0.0968 tp_mean=2.00
k= 5000 f1=0.0038 precision=0.0019 recall=0.4276 tp_mean=9.50
k=10000 f1=0.0030 precision=0.0015 recall=0.6470 tp_mean=15.20
```

Gold rank statistics under this deterministic ranker:

```text
count=251
mean=35326.92
median=7086
p75=36520
p90=92176
p95=162170
max=429598
```

Interpretation:

- Stage 1 recall is solved, but current ranking signal is not enough.
- Global train priors were harmful because they push generic frequent articles into top ranks.
- Type quotas did not materially improve top-13 F1.
- The next useful ranking work is not another source-weight tweak. It should add a stronger query-candidate compatibility signal.

Recommended next ranking features:

1. BGE/docket base-level lexical index, with candidates grouped by `BGE base` or docket base before selecting individual `E.` branches.
2. Court-text BM25 or TF-IDF rerank inside the already inferred family, not globally.
3. Query-to-case issue labels, eventually from LLM once API keys are available.
4. For articles, code-aware query lexical matching and explicit issue terms should dominate global priors.

## Tiered Candidate Pools

The `lean` pool is still too large for ranking:

```text
lean mean_candidates=277331.30 recall=1.000000
```

Three smaller court-cap profiles were tested from the article-compressed pool.

### Tier B

Command shape:

```bash
python3 src/compress_stage1_courts.py \
  --input reports/stage1_val_article_compressed_tight_candidates.csv \
  --output reports/stage1_val_articles_courts_tier_b.csv \
  --profile aggressive \
  --cap BGE:I=6000 --cap BGE:II=2000 --cap BGE:III=8000 --cap BGE:IV=7000 --cap BGE:V=8000 \
  --cap DOCKET:1B_=10000 --cap DOCKET:2C_=10000 --cap DOCKET:4A_=10000 --cap DOCKET:5A_=10000 \
  --cap DOCKET:6B_=10000 --cap DOCKET:7B_=10000 --cap DOCKET:8C_=10000 --cap DOCKET:9C_=10000
```

Result:

```text
mean_candidates=44620.50
mean_recall=0.712622
min_recall=0.545455
missing: 48 BGE, 30 docket
```

This is small enough for ranking experiments, but loses too much recall.

### Tier B+

Result:

```text
mean_candidates=89699.60
mean_recall=0.794177
min_recall=0.636364
missing: 31 BGE, 23 docket
```

Still loses too much BGE.

### Tier B BGE-Safe

Command shape:

```bash
python3 src/compress_stage1_courts.py \
  --input reports/stage1_val_article_compressed_tight_candidates.csv \
  --output reports/stage1_val_articles_courts_tier_b_bge_safe.csv \
  --profile lean \
  --cap DOCKET:1B_=25000 --cap DOCKET:2C_=25000 --cap DOCKET:4A_=25000 --cap DOCKET:5A_=25000 \
  --cap DOCKET:6B_=25000 --cap DOCKET:7B_=25000 --cap DOCKET:8C_=25000 --cap DOCKET:9C_=25000
```

Result:

```text
mean_candidates=100472.10
mean_recall=0.929157
min_recall=0.840000
missing: 23 docket, 0 BGE, 0 article
```

Current recommendation:

- Use `tier_b_bge_safe` as the practical ranking pool.
- Keep `lean` as the recall insurance pool.
- The remaining lost citations are all docket candidates, mostly `1B_`, `6B_`, and `4A_`.
- If ranking speed is the bottleneck, `tier_b` can be used for quick iteration, but it is not safe enough as the final candidate pool.

## Tier A Attempts

Goal: make a small pool for fast ranking iteration, roughly 10k-50k candidates/query.

### Tier A Article Aggressive

Output:

```text
reports/stage1_val_article_compressed_tier_a.csv
```

Article caps:

```text
ZGB=900 OR=700 StPO=700 StGB=600 ZPO=500 IVG=250 SchKG=200 BGG=180 IPRG=150 ATSG=120 StBOG=80 BV=80
```

Result before court compression:

```text
mean_recall=0.747066
min_recall=0.300000
```

Interpretation: too aggressive for article recall. It badly hurts inheritance/ZGB-heavy queries.

### Tier A

Output:

```text
reports/stage1_val_tier_a.csv
```

Uses aggressive article caps plus small court caps:

```text
BGE:I=2500 BGE:II=500 BGE:III=5000 BGE:IV=3500 BGE:V=5000
DOCKET:*_=3000
```

Result:

```text
mean_candidates=18361.50
mean_recall=0.421616
min_recall=0.200000
```

This is small, but not useful as the main pool.

### Tier A Articles-Safe

Output:

```text
reports/stage1_val_tier_a_articles_safe.csv
```

Uses tight article caps from the safe article profile, but small court caps:

```text
mean_candidates=21461.10
mean_recall=0.674551
min_recall=0.500000
```

This shows that most of the damage at this size comes from BGE/docket compression.

### Tier A+

Output:

```text
reports/stage1_val_tier_a_plus.csv
```

Court caps:

```text
BGE:I=6000 BGE:II=1000 BGE:III=12000 BGE:IV=9000 BGE:V=12000
DOCKET:*_=8000
```

Result:

```text
mean_candidates=44666.50
mean_recall=0.741170
min_recall=0.571429
```

Conclusion:

- Simple cap-based Tier A is not good enough.
- Around 20k candidates/query gives recall around 0.42-0.67 depending on article safety.
- Around 45k candidates/query still only gives recall around 0.74.
- To build a useful Tier A, we need base-level or lexical reranking before cutting BGE/docket.
- Keep `tier_b_bge_safe` as the practical pool for now.

## Category Filtering

Scripts:

```text
src/legal_categories.py
src/filter_candidates_by_category.py
```

The category classifier is rule-based. It assigns top categories from query text and maps them to:

- allowed law codes
- allowed BGE roman series
- allowed docket prefixes
- German issue keywords for future reranking

Current categories:

```text
pretrial_detention
disability_insurance
inheritance_will
child_custody_support
contract_tort_damages
property_possession_donation
criminal_public_office
banking_mandate_currency
foreign_person_status
```

Classification command:

```bash
python3 src/legal_categories.py \
  --queries data/val.csv \
  --output reports/val_legal_categories_v2.csv \
  --max-categories 3 \
  --min-categories 1 \
  --threshold-ratio 0.5
```

Filter command:

```bash
python3 src/filter_candidates_by_category.py \
  --candidates reports/stage1_val_broad_candidates_v3.csv \
  --categories reports/val_legal_categories_v2.csv \
  --output reports/stage1_val_category_filtered_v2.csv
```

Result:

```text
mean_candidates=217270.50
mean_recall=1.000000
min_recall=1.000000
full_recall_queries=10/10
```

Then category filter + lean court caps:

```bash
python3 src/compress_stage1_courts.py \
  --input reports/stage1_val_category_filtered_v2.csv \
  --output reports/stage1_val_category_v2_lean.csv \
  --profile lean
```

Result:

```text
mean_candidates=152698.50
mean_recall=1.000000
min_recall=1.000000
full_recall_queries=10/10
```

Interpretation:

- Category filtering works better than naive cap reduction.
- It reduces the recall-safe pool from `lean` 277331/query to 152699/query while preserving val recall 1.0.
- The main rule fix was adding `foreign_person_status`, which rescued val_003's ZGB/BGE III/2C spillover.
- This is the new recall-safe Stage 1 pool.

## Category Plus Smaller Caps

Two post-category cap profiles were tested.

### Category 80k

Output:

```text
reports/stage1_val_category_v2_80k.csv
```

Caps:

```text
BGE:I=10000 BGE:II=3000 BGE:III=20000 BGE:IV=11000 BGE:V=20000
DOCKET:*_=30000
```

Result:

```text
mean_candidates=65750.70
mean_recall=0.864427
min_recall=0.720000
missing: 15 BGE, 23 docket
```

This is a useful fast pool, but not recall-safe enough.

### Category 100k

Output:

```text
reports/stage1_val_category_v2_100k.csv
```

Caps:

```text
BGE:I=12000 BGE:II=4000 BGE:III=23000 BGE:IV=12000 BGE:V=23000
DOCKET:*_=40000
```

Result:

```text
mean_candidates=80395.00
mean_recall=0.938174
min_recall=0.840000
missing: 19 docket, 0 BGE, 0 article
```

Interpretation:

- Category 100k is a good practical pool.
- It preserves all BGE and article gold on val.
- The remaining misses are only docket citations: mostly `1B_`, `6B_`, `4A_`, and `8C_`.
- Use this for ranking experiments where `category_v2_lean` is still too large.

Current pool hierarchy:

```text
category_v2_100k     mean  80395/query recall 0.938
category_v2_lean     mean 152699/query recall 1.000
lean                 mean 277331/query recall 1.000
```

### Category 100k Rescue

The 19 misses in `category_v2_100k` were all docket citations whose categories/prefixes were correct, but whose prefix ranks exceeded the cap.

Missing max ranks by prefix required approximately:

```text
1B_  67000
2C_ 120660
4A_  84702
5A_ 103794
6B_ 274273
7B_  43000
8C_ 102123
9C_  68969
```

These are now captured by the `category_safe` profile in `src/compress_stage1_courts.py`.

Command:

```bash
python3 src/compress_stage1_courts.py \
  --input reports/stage1_val_category_filtered_v2.csv \
  --output reports/stage1_val_category_v2_100k_rescue.csv \
  --profile category_safe
```

Result:

```text
mean_candidates=149117.20
mean_recall=1.000000
min_recall=1.000000
full_recall_queries=10/10
```

Updated pool hierarchy:

```text
category_v2_100k          mean  80395/query recall 0.938  fast, loses docket only
category_v2_100k_rescue   mean 149117/query recall 1.000  current safe pool
category_v2_lean          mean 152699/query recall 1.000  older safe pool
lean                      mean 277331/query recall 1.000  backup
```

## Docket Base Compression

Script:

```text
src/compress_docket_bases.py
```

This compresses `broad_court_prefix` by:

1. grouping citations into docket bases such as `4A_42/2015`
2. ranking bases by their minimum citation rank per query and prefix
3. keeping top-N bases per prefix
4. expanding all `E.` branches for kept bases

This is cleaner than cutting raw citation rank inside a prefix.

### Category Base Rescue

Output:

```text
reports/stage1_val_category_base_rescue.csv
```

Profile:

```text
1B_=5200 2C_=6000 4A_=5000 5A_=7000 6B_=14000 7B_=2500 8C_=7000 9C_=5200
```

Result:

```text
mean_candidates=152436.50
mean_recall=1.000000
```

This preserves full recall, but is not smaller than the current safe pool in a meaningful way.

### Category Base Tuned

Output:

```text
reports/stage1_val_category_base_tuned.csv
```

Profile:

```text
1B_=5200 2C_=6000 4A_=5000 5A_=7000 6B_=10000 7B_=2500 8C_=7000 9C_=5200
```

Result:

```text
mean_candidates=146870.10
mean_recall=0.989655
min_recall=0.896552
full_recall_queries=9/10
```

Interpretation:

- The only remaining misses are three `6B_` docket citations from `val_008`.
- This is a useful middle pool if we are willing to lose a small amount of docket recall.
- The main size bottleneck is still `6B_`; everything else was easy to rescue with modest base caps.

### 6B BM25 Base Rescue

Scripts:

```text
src/build_docket_base_bm25.py
src/augment_docket_bases_from_bm25.py
```

Observation:

- The `category_base_tuned` pool only missed three citations, all from `6B_` in `val_008`.
- Raw prefix/base caps were not enough for those bases, but BM25 over aggregated `6B_` base texts ranked:

```text
6B_1233/2016 -> rank 362
6B_904/2020  -> rank 1512
6B_1110/2014 -> rank 3039
```

This was enough to rescue three missing `6B_` bases by adding BM25 top 4000 base matches back into the pool.

Commands:

```bash
python3 src/build_docket_base_bm25.py \
  --queries data/val.csv \
  --categories reports/val_legal_categories_v3.csv \
  --prefix 6B_ \
  --output reports/val_6b_base_bm25_v2.csv \
  --top-k 5000 \
  --max-chars 4000
```

```bash
python3 src/augment_docket_bases_from_bm25.py \
  --base-candidates reports/stage1_val_category_base_tuned.csv \
  --full-candidates reports/stage1_val_category_filtered_v2.csv \
  --bm25-bases reports/val_6b_base_bm25_v2.csv \
  --prefix 6B_ \
  --top-k 4000 \
  --output reports/stage1_val_category_base_tuned_plus_6b_bm25.csv
```

Result:

```text
mean_candidates=148287.90
mean_recall=1.000000
min_recall=1.000000
full_recall_queries=10/10
```

Current best safe pool:

```text
stage1_val_category_base_tuned_plus_6b_bm25
mean 148288/query
recall 1.000
```

This is slightly smaller than `category_v2_100k_rescue` while preserving full val recall.

### Fast BM25 Rescue From `category_v2_100k`

Goal:

- Keep the smaller `category_v2_100k` pool as the base.
- Only add back docket bases that BM25 can recover cheaply.
- Avoid going all the way back to the full recall-safe rescue pool.

BM25 base files built:

```text
reports/val_1b_base_bm25.csv
reports/val_4a_base_bm25.csv
reports/val_5a_base_bm25.csv
reports/val_6b_base_bm25.csv
reports/val_7b_base_bm25.csv
reports/val_8c_base_bm25.csv
reports/val_9c_base_bm25.csv
```

Recoverable missing docket bases from `category_v2_100k`:

```text
1B_536/2018  -> rank 494
1B_90/2021   -> rank 130
1B_572/2021  -> rank 3421
4A_379/2016  -> rank 927
4A_42/2015   -> rank 4828
5A_561/2020  -> rank 3118
7B_496/2025  -> rank 42
8C_421/2023  -> rank 197
9C_623/2020  -> rank 4823
6B_1110/2014 -> rank 474
6B_1233/2016 -> rank 492
```

Still not recovered by BM25 top 5000:

```text
2C_501/2020
8C_160/2016
8C_510/2020
6B_128/2014
6B_904/2020
```

Working fast profile:

```text
1B_=3500
7B_=100
4A_=5000
5A_=3500
9C_=5000
8C_=250
6B_=500
```

Output:

```text
reports/stage1_val_category_v2_100k_bm25_easy.csv
```

Result:

```text
mean_candidates=113573.90
mean_recall=0.985420
min_recall=0.931034
missing=5
missing prefixes: 8C_=2, 6B_=2, 2C_=1
```

Interpretation:

- This is the current best practical fast pool.
- It improves `category_v2_100k` from `80395/query, recall 0.938` to `113574/query, recall 0.985`.
- The remaining misses are concentrated in hard docket bases that do not show up in BM25 top 5000, so simple lexical rescue is close to exhausted here.

### Stage 1.5 Baseline: Docket-Only Pruning

Script:

```text
src/build_stage15_pool.py
```

Key observation:

- Pruning articles or BGE aggressively breaks recall immediately.
- The only tractable Stage 1.5 rule-based reduction is:
  - keep all article citations
  - keep all BGE bases
  - prune only docket bases

This means Stage 1.5 is really a docket-base selector, not a general candidate selector.

#### 50k Profile

Command:

```bash
python3 src/build_stage15_pool.py \
  --input reports/stage1_val_category_v2_100k_bm25_easy.csv \
  --output reports/stage15_val_docket50k.csv
```

Result:

```text
mean_candidates=49856.90
mean_recall=0.926317
min_recall=0.809524
full_recall_queries=4/10
missing_by_kind=docket only
```

Files:

```text
reports/stage15_val_docket50k.csv
reports/stage15_val_docket50k_recall.csv
reports/stage15_val_docket50k_missing.csv
```

#### 59k Profile

Command:

```bash
python3 src/build_stage15_pool.py \
  --input reports/stage1_val_category_v2_100k_bm25_easy.csv \
  --output reports/stage15_val_docket59k.csv \
  --docket-overall-cap 900 \
  --docket-prefix-cap 320
```

Result:

```text
mean_candidates=58899.10
mean_recall=0.937460
min_recall=0.809524
full_recall_queries=5/10
missing_by_kind=docket only
```

Files:

```text
reports/stage15_val_docket59k.csv
reports/stage15_val_docket59k_recall.csv
reports/stage15_val_docket59k_missing.csv
```

Interpretation:

- These are valid Stage 1.5 baselines.
- They cut the `113k` fast pool roughly in half.
- All remaining misses are docket citations, so this is the right insertion point for local LLM reranking or selector logic.
- The next step should not touch articles or BGE first; it should focus on recovering dropped docket bases from the 50k/59k pools.

### Local-Reasoned Docket Overrides

The Anthropic route was slower than it should have been because this key was heavily rate limited. A better immediate move was to use local reasoning to widen only the docket prefixes that were clearly under-kept.

`src/build_stage15_pool.py` now supports:

```text
--docket-cap PREFIX=N
```

This lets Stage 1.5 widen only the hard prefixes without reopening everything else.

Best local-reasoned profile:

```text
1B_=4500
7B_=600
8C_=1200
9C_=5000
2C_=1200
6B_=4000
5A_=3500
4A_=1200
```

Output:

```text
reports/reasoned_d.csv
reports/reasoned_d_recall.csv
reports/reasoned_d_missing.csv
```

Result:

```text
mean_candidates=94686.70
mean_recall=0.980658
min_recall=0.931034
full_recall_queries=6/10
missing=7 docket citations only
```

Remaining misses:

```text
7B_12/2025 E. 2.2
7B_496/2025 E. 3.2
8C_160/2016 E. 4.1
8C_510/2020 E. 2.4
2C_501/2020 E. 5.1
6B_128/2014 E. 5.2.2
6B_904/2020 E. 1.1
```

Interpretation:

- This is better than trying to brute-force the selector API under severe rate limits.
- It beats the plain 50k/59k Stage 1.5 profiles while staying below the 113k fast pool.
- The remaining hard cases are still all docket-specific, so any future LLM selector should be restricted to those prefixes only.

### Ranking Baseline On `reasoned_d`

Observation:

- The original ranker over-used global train priors.
- That caused generic articles such as `DBG`, `URG`, `VStG`, and broad constitutional citations to dominate even when they were outside the query's legal category.

Best simple fix:

- keep the existing aggregated score
- filter candidates to category-allowed families only before taking top-k

Script:

```text
src/rank_stage1_allowed.py
```

Inputs:

```text
candidates = reports/reasoned_d.csv
categories = reports/val_legal_categories_v3.csv
```

Output:

```text
reports/reasoned_d_allowed_top13.csv
reports/reasoned_d_allowed_scores.csv
reports/reasoned_d_allowed_top13_eval.csv
```

Result:

```text
macro_f1=0.095065
macro_precision=0.138462
macro_recall=0.077384
```

Comparison:

```text
original reasoned_d top13        0.076876
allowed-only reasoned_d top13    0.095065
```

Interpretation:

- Category-gated ranking is a real improvement.
- This is the current ranking baseline.
- The next gain will not come from more global priors or larger candidate pools.
- It will come from query-candidate compatibility features inside the allowed family, especially for:
  - disability insurance
  - child custody / family law
  - criminal public office (`6B_`)
  - banking / mandate (`4A_`)

### Query-KNN Ranking Prior

The next useful signal was not lexical article/court matching. That direction was noisy and did not beat the category-gated baseline.

What did work:

- build TF-IDF similarity from the English train queries to the target query
- collect gold citations from the nearest train queries
- add that as a citation prior after category gating

Script:

```text
src/rank_allowed_knn.py
```

Best setting so far:

```text
knn_top_n = 20
knn_lambda = 80
disable_category = disability_insurance
```

Rationale:

- global KNN prior helped one inheritance-style query
- but it hurt disability insurance
- disabling KNN only for `disability_insurance` improved the overall macro F1

Outputs:

```text
reports/reasoned_d_allowed_knn_gated_top13.csv
reports/reasoned_d_allowed_knn_gated_scores.csv
reports/reasoned_d_allowed_knn_gated_top13_eval.csv
```

Result:

```text
macro_f1=0.103760
macro_precision=0.146154
macro_recall=0.087384
```

Comparison:

```text
original reasoned_d top13            0.076876
allowed-only top13                   0.095065
allowed + gated query-KNN top13      0.103760
```

Current best ranking baseline:

```text
pool   = reports/reasoned_d.csv
ranker = src/rank_allowed_knn.py
```

### Dynamic K By Top Category

The strongest gain so far came from changing the number of predicted citations per query.

Reason:

- the ranking quality is uneven by category
- some categories want very small `K` (`pretrial_detention`, `contract_tort_damages`)
- some categories want much larger `K` (`disability_insurance`, `criminal_public_office`)

Script:

```text
src/make_dynamic_submission.py
```

Current category-to-K mapping:

```text
pretrial_detention            -> 6
disability_insurance          -> 44
inheritance_will              -> 10
child_custody_support         -> 10
contract_tort_damages         -> 5
property_possession_donation  -> 10
criminal_public_office        -> 51
banking_mandate_currency      -> 13   # fallback default
```

Output:

```text
reports/reasoned_d_allowed_knn_gated_dynamic.csv
reports/reasoned_d_allowed_knn_gated_dynamic_eval.csv
```

Result:

```text
macro_f1=0.138380
macro_precision=0.249011
macro_recall=0.117844
pred_count_mean=16.500
```

Comparison:

```text
reasoned_d original top13                 0.076876
allowed-only top13                        0.095065
allowed + gated query-KNN top13           0.103760
allowed + gated query-KNN + dynamic K     0.138380
```

Current best overall baseline:

```text
pool       = reports/reasoned_d.csv
score file = reports/reasoned_d_allowed_knn_gated_scores.csv
submit     = reports/reasoned_d_allowed_knn_gated_dynamic.csv
```

### Query-Structured Issue Boost

The plain query-structure bonuses did not help by themselves.
The useful move was narrower:

- keep the existing `allowed + gated query-KNN + dynamic K` baseline
- add issue-to-article boosts only for `child_custody_support`
- increase `child_custody_support` prediction count from `10` to `16`

Scripts:

```text
src/extract_query_features.py
src/rank_weighted_query.py
```

Current best output from this branch:

```text
reports/reasoned_d_weighted_issue_dynamic.csv
reports/reasoned_d_weighted_issue_dynamic_eval.csv
reports/reasoned_d_weighted_issue_scores.csv
reports/val_query_features_v1.csv
```

Result:

```text
macro_f1=0.242084
macro_precision=0.342761
macro_recall=0.234727
pred_count_mean=17.700
```

Per-query gain vs previous best:

```text
val_005: 0.000000 -> 0.370370
val_009: 0.000000 -> 0.666667
others : unchanged
```

What changed:

- `val_005` and `val_009` were both `child_custody_support`
- the baseline was dominated by generic `ZGB` articles with high train priors
- the fix was to boost likely `ZGB` families directly from issue cues:
  - contact / visitation -> `Art. 133`, `273`, `274 ZGB`
  - maintenance / custody / prison / enforcement -> `Art. 129`, `277`, `285`, `286`, `288`, `291`, `292`, `308 ZGB`

Current best ranking system:

```text
pool       = reports/reasoned_d.csv
score file = reports/reasoned_d_weighted_issue_scores.csv
submit     = reports/reasoned_d_weighted_issue_dynamic.csv
ranker     = src/rank_weighted_query.py
```

### Category-Specific Citation Families

The same issue-to-citation pattern also worked for three more categories:

- `disability_insurance`
- `criminal_public_office`
- `banking_mandate_currency`

Added idea:

- map issue-heavy queries directly to likely statute families
- lightly boost matching BGE/docket families
- adjust `K` where the category clearly wants more output

Current best output:

```text
reports/reasoned_d_weighted_issue_v2_dynamic.csv
reports/reasoned_d_weighted_issue_v2_dynamic_eval.csv
reports/reasoned_d_weighted_issue_v2_scores.csv
reports/val_query_features_v2.csv
```

Result:

```text
macro_f1=0.340709
macro_precision=0.436950
macro_recall=0.342543
pred_count_mean=18.400
```

Delta vs previous best:

```text
previous best = 0.242084
new best      = 0.340709
```

Per-query gains in this step:

```text
val_002: 0.200000 -> 0.500000
val_008: 0.125000 -> 0.375000
val_010: 0.052632 -> 0.488889
others : unchanged
```

Rules added:

- `disability_insurance`
  - ATSG: `6, 8, 16, 21, 56, 60, 61`
  - IVG: `1, 4, 8, 17, 18d, 28, 29, 69`
  - BGG: `82, 100, 113`
  - BGE V / `8C_` / `9C_` get small boosts

- `criminal_public_office`
  - StGB: `12, 25, 26, 42, 44, 49, 50, 110, 314, 333`
  - StPO: `9, 333, 428, 429, 436`
  - BGG: `100, 107`
  - BV: `29, 32`
  - BGE IV / `6B_` get small boosts

- `banking_mandate_currency`
  - OR: `84, 100, 101, 397`
  - ZPO: `176, 181, 300, 405`
  - ZGB: `2, 4`
  - SchKG: `67`
  - BGG: `100`
  - BGE III / `4A_` get small boosts
  - category `K` increased to `20`

Current best ranking system:

```text
pool       = reports/reasoned_d.csv
score file = reports/reasoned_d_weighted_issue_v2_scores.csv
submit     = reports/reasoned_d_weighted_issue_v2_dynamic.csv
ranker     = src/rank_weighted_query.py
```

### Inheritance And Possession Families

Two more category-specific family rules improved the current best again:

- `inheritance_will`
- `property_possession_donation`

Current best output:

```text
reports/reasoned_d_weighted_issue_v3_dynamic.csv
reports/reasoned_d_weighted_issue_v3_dynamic_eval.csv
reports/reasoned_d_weighted_issue_v3_scores.csv
reports/val_query_features_v3.csv
```

Result:

```text
macro_f1=0.380924
macro_precision=0.459807
macro_recall=0.397807
pred_count_mean=19.200
```

Delta vs previous best:

```text
previous best = 0.340709
new best      = 0.380924
```

Per-query gains in this step:

```text
val_004: 0.200000 -> 0.583333
val_007: 0.344828 -> 0.363636
others : unchanged
```

Rules added:

- `inheritance_will`
  - ZGB: `458, 467, 469, 471, 505, 520a`
  - OR: `20`
  - BGG: `100`
  - BGE III gets a small boost
  - category `K` increased to `14`

- `property_possession_donation`
  - ZGB: `3, 8, 16, 197, 641, 933, 934, 940`
  - IPRG: `98, 100`
  - OR: `15, 245`
  - StGB: `292`
  - BGE III gets a small boost
  - category `K` increased to `14`

Current best ranking system:

```text
pool       = reports/reasoned_d.csv
score file = reports/reasoned_d_weighted_issue_v3_scores.csv
submit     = reports/reasoned_d_weighted_issue_v3_dynamic.csv
ranker     = src/rank_weighted_query.py
```

### Dynamic K Refinement

The remaining small gain came from tightening `K` for two categories:

- `pretrial_detention`: `6 -> 5`
- `contract_tort_damages`: `5 -> 3`

Current best output:

```text
reports/reasoned_d_weighted_issue_v4_dynamic.csv
reports/reasoned_d_weighted_issue_v4_dynamic_eval.csv
reports/reasoned_d_weighted_issue_v4_scores.csv
reports/val_query_features_v4.csv
```

Result:

```text
macro_f1=0.383819
macro_precision=0.516473
macro_recall=0.397807
pred_count_mean=18.800
```

Delta vs previous best:

```text
previous best = 0.380924
new best      = 0.383819
```

Per-query gains in this step:

```text
val_006: 0.260870 -> 0.285714
val_001: 0.125000 -> 0.127660
val_003: 0.075472 -> 0.076923
```

Current best ranking system:

```text
pool       = reports/reasoned_d.csv
score file = reports/reasoned_d_weighted_issue_v4_scores.csv
submit     = reports/reasoned_d_weighted_issue_v4_dynamic.csv
ranker     = src/rank_weighted_query.py
```

### Pretrial LLM Selector Scaffold

The remaining bottleneck is `pretrial_detention`, especially the court-side (`1B_/7B_`, `BGE I/IV`).

Heuristic pushes did not improve beyond the current best, so the next step is an LLM selector over pretrial court bases only.

Added scripts:

```text
src/prepare_pretrial_court_selector_payload.py
src/run_base_selector_llm.py
src/apply_pretrial_court_selector_output.py
```

Prepared artifacts:

```text
reports/pretrial_court_selector_summary.csv
reports/pretrial_court_selector_payload.jsonl
```

Current payload shape:

```text
queries=2
needed_bases=190
```

Run sequence after `ANTHROPIC_API_KEY` is available in the environment:

```text
python src/run_base_selector_llm.py \
  --input reports/pretrial_court_selector_payload.jsonl \
  --output reports/pretrial_court_selector_selected.jsonl

python src/apply_pretrial_court_selector_output.py \
  --scores reports/reasoned_d_weighted_issue_v4_scores.csv \
  --selector-output reports/pretrial_court_selector_selected.jsonl \
  --output reports/reasoned_d_weighted_issue_v4_pretrial_llm.csv
```

Intended use:

- keep the strong article-side heuristic ranker
- let the LLM select only a few pretrial court bases
- merge those bases back with a small `article_k + court_k` quota
