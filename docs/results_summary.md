# 結果サマリ

## 最終順位

- Private leaderboard: `20位`（ユーザー申告）

## このセッションで確認できたベストスコア

### Private leaderboard

| Submission | Private | Public | 補足 |
| --- | ---: | ---: | --- |
| `submissions/semantic_lexical_clean_top13.csv` | `0.24091` | `0.24417` | この repo に残っている private best |

### Public leaderboard

| Submission | Score | 補足 |
| --- | ---: | --- |
| `submissions/v20c_plus_v21_13th.csv` | `0.25173` | この repo に残っている public best |
| `submissions/v20c_plus_current_13th.csv` | `0.24782` | 同系統の近縁提出 |
| `submissions/submission_weighted_issue_v4_conservative_a_kaggle.csv` | `0.18008` | 新しい local retrieval/ranking 系の public best |
| `submissions/submission_weighted_issue_v4_midrange_kaggle.csv` | `0.17589` | dynamic-K を少し緩めた版 |
| `submissions/submission_weighted_issue_v4_test_kaggle.csv` | `0.1708` | 新しい pipeline の初期提出 |

過去の履歴として:

- `submission.csv` のメモ `v20b: TOP_K=13, dataset v12 (=v10 config)` は public LB `0.26876`
  - ただし該当ファイル本体は repo には残っていません

### Validation

新しい pipeline の best validation:

| Artifact | Value |
| --- | ---: |
| `reports/reasoned_d_weighted_issue_v4_dynamic_eval.csv` | `macro_f1 = 0.383819` |
|  | `macro_precision = 0.516473` |
|  | `macro_recall = 0.397807` |
|  | `pred_count_mean = 18.8` |

## うまくいったこと

### Leaderboard 観点

- public で強かったのは [`submissions/`](../submissions) にある旧 `v20/v21` 系提出
- private で最も強かったのは [`submissions/semantic_lexical_clean_top13.csv`](../submissions/semantic_lexical_clean_top13.csv)
- `13件固定` は broad な dynamic-K より一貫して強かった
- 広い retrieval と heavy な rule-based reranking は、そのまま public LB の改善にはつながらなかった

### 研究・実装観点

- Stage 1 candidate recall はかなり高くまで押し上げられた
- category-based filtering は候補数削減に有効だった
- repo には今後使い回せる以下の部品が残った
  - recall-first candidate generation
  - stage 1.5 compression
  - legal-category routing
  - weighted reranking
  - local / LLM selector の足場

## うまくいかなかったこと

- 旧 high-precision 提出を、完全に local reranking で置き換えること
- public test に対する大きい dynamic-K 出力
- merged candidate pool からの aggressive な全再選抜
- `v21` と新しい rule-heavy submission の素朴なアンサンブル

## 実務上の結論

このコンペでは、強いパターンはかなり明確でした。

1. 最終提出は短く保つ
2. precision を最優先する
3. 汎用的な手続条文を増やしすぎない

この repo は次の2つの意味で価値があります。

- 強かった旧 submission 群と、private best artifact の記録
- 将来の legal retrieval 実験に使える基盤コード
