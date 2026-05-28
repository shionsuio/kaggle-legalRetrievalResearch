import argparse
import re
from pathlib import Path

import pandas as pd

from rank_stage1_candidates import build_scores


def article_code(citation: str) -> str:
    match = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", str(citation))
    return match.group(1) if match else ""


def bge_series(citation: str) -> str:
    match = re.match(r"BGE\s+\d+\s+([IVX]+)\s+\d+", str(citation))
    return match.group(1) if match else ""


def docket_prefix(citation: str) -> str:
    match = re.match(r"([1-9][A-Z]_)", str(citation))
    return match.group(1) if match else ""


def citation_type(citation: str) -> str:
    if citation.startswith("Art."):
        return "article"
    if citation.startswith("BGE"):
        return "bge"
    if re.match(r"^[1-9][A-Z]_", citation):
        return "docket"
    return "other"


def split_values(grouped: pd.core.groupby.SeriesGroupBy) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for qid, values in grouped:
        items = set()
        for value in values.dropna().astype(str):
            items.update(part for part in value.split("|") if part)
        result[qid] = items
    return result


def filter_allowed(scores: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    cat_group = categories.groupby("query_id")
    allowed_codes = split_values(cat_group["codes"])
    allowed_bge = split_values(cat_group["bge_series"])
    allowed_dockets = split_values(cat_group["docket_prefixes"])

    df = scores.copy()
    df["type"] = df["citation"].map(citation_type)
    df["code"] = df["citation"].map(article_code)
    df["series"] = df["citation"].map(bge_series)
    df["prefix"] = df["citation"].map(docket_prefix)

    keep = pd.Series(False, index=df.index)
    keep |= pd.Series([
        code in allowed if isinstance(allowed, set) and pd.notna(code) else False
        for code, allowed in zip(df["code"], df["query_id"].map(allowed_codes))
    ], index=df.index)
    keep |= pd.Series([
        series in allowed if isinstance(allowed, set) and pd.notna(series) else False
        for series, allowed in zip(df["series"], df["query_id"].map(allowed_bge))
    ], index=df.index)
    keep |= pd.Series([
        prefix in allowed if isinstance(allowed, set) and pd.notna(prefix) else False
        for prefix, allowed in zip(df["prefix"], df["query_id"].map(allowed_dockets))
    ], index=df.index)
    return df.loc[keep, scores.columns]


def make_submission(scores: pd.DataFrame, top_k: int) -> pd.DataFrame:
    rows = []
    for query_id, group in scores.groupby("query_id", sort=False):
        ordered = group.sort_values(["score", "min_rank", "citation"], ascending=[False, True, True])
        citations = ordered.head(top_k)["citation"].tolist()
        rows.append({"query_id": query_id, "predicted_citations": ";".join(citations)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--submission-output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--top-k", type=int, default=13)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    train = pd.read_csv(args.train)
    categories = pd.read_csv(args.categories)

    scores = build_scores(candidates, train, bm25=None)
    allowed = filter_allowed(scores, categories)
    submission = make_submission(allowed, args.top_k)

    args.submission_output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_output, index=False)
    print(f"wrote_submission={args.submission_output}")

    if args.scores_output:
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        allowed.to_csv(args.scores_output, index=False)
        print(f"wrote_scores={args.scores_output}")

    print(f"queries={submission['query_id'].nunique()} top_k={args.top_k}")


if __name__ == "__main__":
    main()
