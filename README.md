# Kaggle Swiss Legal Retrieval Research

Kaggle コンペ `llm-agentic-legal-information-retrieval` 向けの、スイス法 citation retrieval 実験リポジトリです。

このリポジトリには大きく2系統の作業があります。

- [`src/`](./src) 以下の、新しい recall-first retrieval + rule-based reranking パイプライン
- [`submissions/`](./submissions) 以下の、実際の leaderboard ではこちらの方が強かった旧 submission 群

## 結果

- この repo に残っている **private best**: `0.24091`
  - public score: `0.24417`
  - ファイル: [`submissions/semantic_lexical_clean_top13.csv`](./submissions/semantic_lexical_clean_top13.csv)
- この repo に残っている **public best**: `0.25173`
  - ファイル: [`submissions/v20c_plus_v21_13th.csv`](./submissions/v20c_plus_v21_13th.csv)
- 新しい local rule-heavy pipeline の best public: `0.18008`
  - ファイル: [`submissions/submission_weighted_issue_v4_conservative_a_kaggle.csv`](./submissions/submission_weighted_issue_v4_conservative_a_kaggle.csv)
- 新しい pipeline の best validation:
  - `macro_f1 = 0.383819`
  - ファイル:
    - [`reports/reasoned_d_weighted_issue_v4_dynamic.csv`](./reports/reasoned_d_weighted_issue_v4_dynamic.csv)
    - [`reports/reasoned_d_weighted_issue_v4_dynamic_eval.csv`](./reports/reasoned_d_weighted_issue_v4_dynamic_eval.csv)
- 最終 Kaggle 結果: private leaderboard `20位`（ユーザー申告）

実務上の結論は以下です。

- private best と public best は同じ提出物ではなかった
- このコンペでは、広い recall より **少数高精度の最終 citation 集合** の方が強かった
- 新しい retrieval/reranking 実装は研究基盤としては有用だったが、leaderboard 用の最強提出にはならなかった

## リポジトリ構成

- [`src/`](./src): 候補生成、圧縮、rerank、ensemble、local selector 実験
- [`docs/stage1_recall_pipeline.md`](./docs/stage1_recall_pipeline.md): 新しい pipeline の詳細な実験ログ
- [`submissions/`](./submissions): Kaggle 提出物
- [`reports/`](./reports): 中間生成物、validation 結果、診断ファイル
- 各 notebook ディレクトリ: 取り込んだ baseline や scratch work

## 入口

最終結果だけ見たい場合:

- 結果サマリ: [`docs/results_summary.md`](./docs/results_summary.md)
- 実験ログ全体: [`docs/stage1_recall_pipeline.md`](./docs/stage1_recall_pipeline.md)

新しい pipeline の主要コードだけ見たい場合:

- カテゴリ分類: [`src/legal_categories.py`](./src/legal_categories.py)
- Stage 1 broad candidates: [`src/build_stage1_candidates.py`](./src/build_stage1_candidates.py)
- Stage 1.5 compression: [`src/build_stage15_pool.py`](./src/build_stage15_pool.py)
- weighted reranker: [`src/rank_weighted_query.py`](./src/rank_weighted_query.py)

最終提出物を直接見たい場合:

- private best: [`submissions/semantic_lexical_clean_top13.csv`](./submissions/semantic_lexical_clean_top13.csv)
- public best: [`submissions/v20c_plus_v21_13th.csv`](./submissions/v20c_plus_v21_13th.csv)

## 新しい Pipeline の再現

broad candidates を作る:

```bash
python3 src/build_stage1_candidates.py \
  --queries data/test.csv \
  --semantic external/legal-ir-semantic-citations-v1/semantic_citations.csv \
  --output reports/stage1_test_broad_candidates_v3.csv \
  --knn-top 80 \
  --cooc-top 120 \
  --family-top 120 \
  --code-top 300 \
  --broad-law \
  --broad-court
```

local `reasoned_d` pool に圧縮する:

```bash
python3 src/build_stage15_pool.py \
  --input reports/stage1_test_broad_candidates_v3.csv \
  --output reports/stage1_test_reasoned_d.csv \
  --article-overall-cap 10000 \
  --article-code-cap 10000 \
  --bge-overall-cap 10000 \
  --bge-series-cap 10000 \
  --docket-overall-cap 500 \
  --docket-prefix-cap 180 \
  --docket-cap 1B_=4500 \
  --docket-cap 7B_=600 \
  --docket-cap 8C_=1200 \
  --docket-cap 9C_=5000 \
  --docket-cap 2C_=1200 \
  --docket-cap 6B_=4000 \
  --docket-cap 5A_=3500 \
  --docket-cap 4A_=1200
```

query を分類して rank する:

```bash
python3 src/legal_categories.py \
  --queries data/test.csv \
  --output reports/test_legal_categories_v3.csv

python3 src/rank_weighted_query.py \
  --candidates reports/stage1_test_reasoned_d.csv \
  --queries data/test.csv \
  --categories reports/test_legal_categories_v3.csv \
  --submission-output submissions/submission_weighted_issue_v4_test.csv \
  --scores-output reports/test_weighted_issue_v4_scores.csv \
  --features-output reports/test_query_features_v4.csv
```

## 補足

- 通常の Kaggle workflow では `data/`, `reports/`, `submissions/` は大きくなりやすいですが、ローカルに残っている生成物は分析には有用です。
- 新しい retrieval/reranking 系コードは leaderboard 最強ではありませんでしたが、今後の legal retrieval 実験用インフラとしては再利用価値があります。
