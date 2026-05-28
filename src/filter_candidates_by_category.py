import argparse
import re
from pathlib import Path

import pandas as pd


ALWAYS_KEEP_SOURCES = {
    "explicit",
    "semantic",
    "article_family",
    "cooc_from_article",
    "cooc_from_exact",
    "code_gold_prior",
    "train_knn_gold",
}


def article_code(citation: str) -> str | None:
    match = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", str(citation))
    return match.group(1) if match else None


def bge_series(citation: str) -> str | None:
    match = re.match(r"BGE\s+\d+\s+([IVX]+)\s+\d+", str(citation))
    return match.group(1) if match else None


def docket_prefix(citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_)", str(citation))
    return match.group(1) if match else None


def split_values(grouped: pd.core.groupby.SeriesGroupBy) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for qid, values in grouped:
        items = set()
        for value in values.dropna().astype(str):
            items.update(part for part in value.split("|") if part)
        result[qid] = items
    return result


def filter_candidates(candidates: pd.DataFrame, categories: pd.DataFrame, keep_always: bool) -> pd.DataFrame:
    cat_group = categories.groupby("query_id")
    allowed_codes = split_values(cat_group["codes"])
    allowed_bge = split_values(cat_group["bge_series"])
    allowed_dockets = split_values(cat_group["docket_prefixes"])

    df = candidates.copy()
    df["article_code"] = df["citation"].map(article_code)
    df["bge_series"] = df["citation"].map(bge_series)
    df["docket_prefix"] = df["citation"].map(docket_prefix)
    df["allowed_codes"] = df["query_id"].map(allowed_codes)
    df["allowed_bge"] = df["query_id"].map(allowed_bge)
    df["allowed_dockets"] = df["query_id"].map(allowed_dockets)

    keep = pd.Series(False, index=df.index)
    if keep_always:
        keep |= df["source"].isin(ALWAYS_KEEP_SOURCES)

    keep |= [
        code in allowed if isinstance(allowed, set) and pd.notna(code) else False
        for code, allowed in zip(df["article_code"], df["allowed_codes"])
    ]
    keep |= [
        series in allowed if isinstance(allowed, set) and pd.notna(series) else False
        for series, allowed in zip(df["bge_series"], df["allowed_bge"])
    ]
    keep |= [
        prefix in allowed if isinstance(allowed, set) and pd.notna(prefix) else False
        for prefix, allowed in zip(df["docket_prefix"], df["allowed_dockets"])
    ]

    return df.loc[keep, candidates.columns]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-keep-always", action="store_true")
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    categories = pd.read_csv(args.categories)
    out = filter_candidates(candidates, categories, keep_always=not args.no_keep_always)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    before = candidates.groupby("query_id")["citation"].nunique()
    after = out.groupby("query_id")["citation"].nunique()
    print(f"wrote={args.output}")
    print(f"rows_before={len(candidates)} rows_after={len(out)} kept={len(out) / len(candidates):.4f}")
    print(f"mean_unique_before={before.mean():.2f} mean_unique_after={after.mean():.2f}")
    print(out["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
