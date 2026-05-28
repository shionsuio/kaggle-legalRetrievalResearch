import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from rank_stage1_allowed import filter_allowed, make_submission
from rank_stage1_candidates import build_scores


def parse_citations(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def build_knn_prior(train: pd.DataFrame, queries: pd.DataFrame, top_n: int) -> dict[str, dict[str, float]]:
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        stop_words="english",
        sublinear_tf=True,
    )
    train_matrix = vectorizer.fit_transform(train["query"].fillna(""))
    query_matrix = vectorizer.transform(queries["query"].fillna(""))
    sim = linear_kernel(query_matrix, train_matrix)

    prior: dict[str, dict[str, float]] = {}
    for q_idx, row in enumerate(queries.itertuples(index=False)):
        nn_idx = sim[q_idx].argsort()[::-1][:top_n]
        weights: dict[str, float] = {}
        for idx in nn_idx:
            score = float(sim[q_idx, idx])
            if score <= 0:
                continue
            for citation in parse_citations(train.iloc[int(idx)]["gold_citations"]):
                weights[citation] = weights.get(citation, 0.0) + score
        prior[row.query_id] = weights
    return prior


def rerank(scores: pd.DataFrame, knn_prior: dict[str, dict[str, float]], lambda_knn: float) -> pd.DataFrame:
    out = scores.copy()
    out["knn_prior"] = [
        knn_prior.get(qid, {}).get(citation, 0.0)
        for qid, citation in zip(out["query_id"], out["citation"])
    ]
    out["score"] = out["score"] + lambda_knn * out["knn_prior"]
    return out


def split_values(grouped: pd.core.groupby.SeriesGroupBy) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for qid, values in grouped:
        items = set()
        for value in values.dropna().astype(str):
            items.update(part for part in value.split("|") if part)
        result[qid] = items
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--submission-output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--top-k", type=int, default=13)
    parser.add_argument("--knn-top-n", type=int, default=20)
    parser.add_argument("--knn-lambda", type=float, default=80.0)
    parser.add_argument("--disable-category", action="append", default=[], help="Disable KNN for these categories")
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    train = pd.read_csv(args.train)
    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories)

    scores = build_scores(candidates, train, bm25=None)
    allowed = filter_allowed(scores, categories)
    knn_prior = build_knn_prior(train, queries, args.knn_top_n)
    reranked = rerank(allowed, knn_prior, args.knn_lambda)
    if args.disable_category:
        category_map = split_values(categories.groupby("query_id")["category"])
        disabled = set(args.disable_category)
        mask = reranked["query_id"].map(lambda qid: bool(category_map.get(qid, set()) & disabled))
        reranked.loc[mask, "score"] = allowed.loc[mask, "score"].to_numpy()
        reranked.loc[mask, "knn_prior"] = 0.0
    submission = make_submission(reranked, args.top_k)

    args.submission_output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_output, index=False)
    print(f"wrote_submission={args.submission_output}")

    if args.scores_output:
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        reranked.to_csv(args.scores_output, index=False)
        print(f"wrote_scores={args.scores_output}")

    print(f"queries={submission['query_id'].nunique()} top_k={args.top_k}")


if __name__ == "__main__":
    main()
