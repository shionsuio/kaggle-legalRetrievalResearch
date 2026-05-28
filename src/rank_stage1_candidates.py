import argparse
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from lexical_laws import article_key, canonicalize_citation, parse_citations


SOURCE_WEIGHTS = {
    "explicit": 1000.0,
    "semantic": 300.0,
    "article_family": 260.0,
    "cooc_from_exact": 220.0,
    "cooc_from_article": 200.0,
    "code_gold_prior": 70.0,
    "train_knn_gold": 70.0,
    "code_family": 36.0,
    "broad_code_all": 3.0,
    "broad_bge_roman": 3.0,
    "broad_court_prefix": 2.5,
    "bm25_laws": 70.0,
    "bm25_courts": 55.0,
}


def citation_type(citation: str) -> str:
    if citation.startswith("Art."):
        return "article"
    if citation.startswith("BGE"):
        return "bge"
    if re.match(r"^[1-9][A-Z]_", citation):
        return "docket"
    return "other"


def court_base(citation: str) -> str:
    bge = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", citation)
    if bge:
        return bge.group(1)
    docket = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", citation)
    if docket:
        return docket.group(1)
    return citation


def build_train_priors(train: pd.DataFrame) -> tuple[Counter, Counter, Counter]:
    exact = Counter()
    base = Counter()
    family = Counter()
    for citations in train["gold_citations"].map(parse_citations):
        for citation in citations:
            citation = canonicalize_citation(citation)
            exact[citation] += 1
            base[court_base(citation)] += 1
            key = article_key(citation)
            if key:
                family[key] += 1
    return exact, base, family


def build_scores(candidates: pd.DataFrame, train: pd.DataFrame, bm25: pd.DataFrame | None) -> pd.DataFrame:
    candidates = candidates.copy()
    candidates["citation"] = candidates["citation"].map(canonicalize_citation)

    if bm25 is not None and not bm25.empty:
        bm25 = bm25.copy()
        bm25["citation"] = bm25["citation"].map(canonicalize_citation)
        candidates = pd.concat([candidates, bm25[candidates.columns]], ignore_index=True)

    exact_prior, base_prior, family_prior = build_train_priors(train)

    candidates["source_weight"] = candidates["source"].map(SOURCE_WEIGHTS).fillna(1.0)
    candidates["rank_safe"] = candidates["rank"].clip(lower=1).astype(float)
    candidates["raw_score"] = candidates["score"].fillna(0).clip(lower=0).astype(float)
    candidates["row_score"] = (
        candidates["source_weight"] / candidates["rank_safe"].pow(0.5)
        + candidates["raw_score"].map(math.log1p) * (candidates["source_weight"] / 12.0)
    )

    grouped = candidates.groupby(["query_id", "citation"], sort=False)
    scores = grouped["row_score"].sum().rename("source_score").reset_index()
    scores["type"] = scores["citation"].map(citation_type)
    scores["base"] = scores["citation"].map(court_base)
    scores["article_key"] = scores["citation"].map(lambda citation: article_key(citation) or "")
    scores["train_exact_prior"] = scores["citation"].map(exact_prior).fillna(0).astype(float)
    scores["train_base_prior"] = scores["base"].map(base_prior).fillna(0).astype(float)
    scores["train_article_prior"] = scores["article_key"].map(family_prior).fillna(0).astype(float)

    source_count = grouped["source"].nunique().rename("source_count").reset_index()
    min_rank = grouped["rank"].min().rename("min_rank").reset_index()
    scores = scores.merge(source_count, on=["query_id", "citation"], how="left")
    scores = scores.merge(min_rank, on=["query_id", "citation"], how="left")

    scores["prior_score"] = (
        4.0 * scores["train_exact_prior"].map(math.log1p)
        + 3.0 * scores["train_base_prior"].map(math.log1p)
        + 2.0 * scores["train_article_prior"].map(math.log1p)
    )
    scores["type_bias"] = scores["type"].map({"article": 3.0, "bge": 2.0, "docket": 1.5}).fillna(0.0)
    scores["score"] = (
        scores["source_score"]
        + scores["prior_score"]
        + 8.0 * scores["source_count"].map(math.log1p)
        + scores["type_bias"]
    )
    return scores.sort_values(["query_id", "score", "min_rank", "citation"], ascending=[True, False, True, True])


def make_submission(scores: pd.DataFrame, top_k: int) -> pd.DataFrame:
    rows = []
    for query_id, group in scores.groupby("query_id", sort=False):
        citations = group.head(top_k)["citation"].tolist()
        rows.append({"query_id": query_id, "predicted_citations": ";".join(citations)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--bm25")
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--submission-output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=13)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    train = pd.read_csv(args.train)
    bm25 = pd.read_csv(args.bm25) if args.bm25 else None

    scores = build_scores(candidates, train, bm25)
    submission = make_submission(scores, args.top_k)

    args.submission_output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_output, index=False)
    print(f"wrote_submission={args.submission_output}")

    if args.scores_output:
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.scores_output, index=False)
        print(f"wrote_scores={args.scores_output}")

    print(f"queries={submission['query_id'].nunique()} top_k={args.top_k}")


if __name__ == "__main__":
    main()
