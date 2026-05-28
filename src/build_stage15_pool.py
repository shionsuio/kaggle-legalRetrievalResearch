import argparse
import math
import re
from pathlib import Path

import pandas as pd


SOURCE_WEIGHTS = {
    "explicit": 1000.0,
    "semantic": 300.0,
    "article_family": 260.0,
    "cooc_from_exact": 220.0,
    "cooc_from_article": 200.0,
    "code_gold_prior": 80.0,
    "train_knn_gold": 80.0,
    "code_family": 36.0,
    "broad_code_all": 3.5,
    "broad_bge_roman": 3.0,
    "broad_court_prefix": 2.5,
}

HIGH_CONFIDENCE_SOURCES = {
    "explicit",
    "semantic",
    "article_family",
    "cooc_from_exact",
    "cooc_from_article",
    "code_gold_prior",
    "train_knn_gold",
    "code_family",
}


def normalize_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\u2011", "-")).strip()


def canonicalize_citation(value: str) -> str:
    value = normalize_spaces(value).rstrip(".,;:")
    value = re.sub(r"\bCO$", "OR", value)
    return value


def citation_type(citation: str) -> str:
    if citation.startswith("Art."):
        return "article"
    if citation.startswith("BGE"):
        return "bge"
    if re.match(r"^[1-9][A-Z]_", citation):
        return "docket"
    return "other"


def article_code(citation: str) -> str:
    match = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", citation)
    return match.group(1) if match else ""


def bge_series(citation: str) -> str:
    match = re.match(r"BGE\s+\d+\s+([IVX]+)\s+\d+", citation)
    return match.group(1) if match else ""


def docket_prefix(citation: str) -> str:
    match = re.match(r"([1-9][A-Z]_)", citation)
    return match.group(1) if match else ""


def base_id(citation: str) -> str:
    match = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", citation)
    if match:
        return match.group(1)
    match = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", citation)
    if match:
        return match.group(1)
    return citation


def row_score(df: pd.DataFrame) -> pd.Series:
    source_weight = df["source"].map(SOURCE_WEIGHTS).fillna(1.0)
    rank_term = source_weight / df["rank"].clip(lower=1).astype(float).pow(0.5)
    raw_score = df["score"].fillna(0).clip(lower=0).astype(float).map(math.log1p)
    return rank_term + raw_score * (source_weight / 12.0)


def aggregate_citations(candidates: pd.DataFrame) -> pd.DataFrame:
    df = candidates.copy()
    df["citation"] = df["citation"].map(canonicalize_citation)
    df["type"] = df["citation"].map(citation_type)
    df["code"] = df["citation"].map(article_code)
    df["series"] = df["citation"].map(bge_series)
    df["prefix"] = df["citation"].map(docket_prefix)
    df["base"] = df["citation"].map(base_id)
    df["row_score"] = row_score(df)
    df["is_high_conf"] = df["source"].isin(HIGH_CONFIDENCE_SOURCES)

    grouped = df.groupby(["query_id", "citation"], sort=False)
    out = grouped.agg(
        type=("type", "first"),
        code=("code", "first"),
        series=("series", "first"),
        prefix=("prefix", "first"),
        base=("base", "first"),
        score=("row_score", "sum"),
        best_rank=("rank", "min"),
        source_count=("source", "nunique"),
        any_high_conf=("is_high_conf", "max"),
    ).reset_index()
    out["score"] = out["score"] + out["source_count"].map(math.log1p) * 6.0
    return out


def keep_top_within_group(
    df: pd.DataFrame,
    group_cols: list[str],
    score_col: str,
    top_k: int,
    min_keep_if_present: bool = True,
) -> pd.DataFrame:
    if df.empty or top_k <= 0:
        return df.iloc[0:0].copy()
    tie_col = "citation" if "citation" in df.columns else "base" if "base" in df.columns else score_col
    ranked = df.sort_values(
        group_cols + [score_col, "best_rank", tie_col],
        ascending=[True] * len(group_cols) + [False, True, True],
    ).copy()
    ranked["pos"] = ranked.groupby(group_cols).cumcount() + 1
    keep = ranked["pos"] <= top_k
    if min_keep_if_present:
        keep |= ranked["pos"] == 1
    return ranked.loc[keep, df.columns]


def select_articles(citations: pd.DataFrame, overall_cap: int, per_code_cap: int) -> pd.DataFrame:
    articles = citations[citations["type"].eq("article")].copy()
    if articles.empty:
        return articles
    per_code = keep_top_within_group(articles, ["query_id", "code"], "score", per_code_cap)
    overall = keep_top_within_group(articles, ["query_id"], "score", overall_cap, min_keep_if_present=False)
    out = pd.concat([per_code, overall], ignore_index=True).drop_duplicates(["query_id", "citation"])
    return out


def aggregate_bases(citations: pd.DataFrame, wanted_type: str) -> pd.DataFrame:
    part = citations[citations["type"].eq(wanted_type)].copy()
    if part.empty:
        return part
    first_group = "series" if wanted_type == "bge" else "prefix"
    out = part.groupby(["query_id", "base"], sort=False).agg(
        score=("score", "sum"),
        best_rank=("best_rank", "min"),
        members=("citation", "nunique"),
        family=(first_group, "first"),
        any_high_conf=("any_high_conf", "max"),
    ).reset_index()
    out["score"] = out["score"] + out["members"].map(math.log1p) * 2.0 + out["any_high_conf"].astype(float) * 30.0
    return out


def select_bases(
    bases: pd.DataFrame,
    family_col: str,
    overall_cap: int,
    per_family_cap: int,
    family_caps: dict[str, int] | None = None,
) -> pd.DataFrame:
    if bases.empty:
        return bases
    family_caps = family_caps or {}
    ranked = bases.sort_values(["query_id", family_col, "score", "best_rank", "base"], ascending=[True, True, False, True, True]).copy()
    ranked["pos"] = ranked.groupby(["query_id", family_col]).cumcount() + 1
    ranked["family_cap"] = ranked[family_col].map(family_caps).fillna(per_family_cap)
    per_family = ranked.loc[(ranked["pos"] <= ranked["family_cap"]) | (ranked["pos"] == 1), bases.columns]
    overall = keep_top_within_group(bases, ["query_id"], "score", overall_cap, min_keep_if_present=False)
    out = pd.concat([per_family, overall], ignore_index=True).drop_duplicates(["query_id", "base"])
    return out


def parse_overrides(values: list[str]) -> dict[str, int]:
    out = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected FAMILY=N, got {value!r}")
        family, raw = value.split("=", 1)
        out[family] = int(raw)
    return out


def materialize_pool(
    original: pd.DataFrame,
    citations: pd.DataFrame,
    keep_articles: pd.DataFrame,
    keep_bge_bases: pd.DataFrame,
    keep_docket_bases: pd.DataFrame,
) -> pd.DataFrame:
    strong = citations[citations["any_high_conf"]].copy()
    strong = strong[["query_id", "citation"]].drop_duplicates()

    article_keep = keep_articles[["query_id", "citation"]].drop_duplicates()
    base_keep = pd.concat(
        [
            keep_bge_bases[["query_id", "base"]],
            keep_docket_bases[["query_id", "base"]],
        ],
        ignore_index=True,
    ).drop_duplicates()

    df = original.copy()
    df["citation"] = df["citation"].map(canonicalize_citation)
    df["base"] = df["citation"].map(base_id)
    df["type"] = df["citation"].map(citation_type)
    df = df.merge(strong.assign(keep_strong=True), on=["query_id", "citation"], how="left")
    df = df.merge(article_keep.assign(keep_article=True), on=["query_id", "citation"], how="left")
    df = df.merge(base_keep.assign(keep_base=True), on=["query_id", "base"], how="left")

    keep_strong = df["keep_strong"].eq(True)
    keep_article = df["keep_article"].eq(True)
    keep_base = df["keep_base"].eq(True)
    keep = keep_strong | keep_article
    keep |= df["type"].isin(["bge", "docket"]) & keep_base
    out = df.loc[keep, original.columns]
    return out.drop_duplicates(["query_id", "citation", "source"], keep="first")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--article-overall-cap", type=int, default=10000)
    parser.add_argument("--article-code-cap", type=int, default=10000)
    parser.add_argument("--bge-overall-cap", type=int, default=10000)
    parser.add_argument("--bge-series-cap", type=int, default=10000)
    parser.add_argument("--docket-overall-cap", type=int, default=500)
    parser.add_argument("--docket-prefix-cap", type=int, default=180)
    parser.add_argument("--docket-cap", action="append", default=[], help="Override per prefix, e.g. 1B_=1500")
    parser.add_argument("--stats-output", type=Path)
    args = parser.parse_args()

    candidates = pd.read_csv(args.input)
    citations = aggregate_citations(candidates)
    keep_articles = select_articles(citations, args.article_overall_cap, args.article_code_cap)
    bge_bases = aggregate_bases(citations, "bge")
    keep_bge_bases = select_bases(bge_bases, "family", args.bge_overall_cap, args.bge_series_cap)
    docket_bases = aggregate_bases(citations, "docket")
    keep_docket_bases = select_bases(
        docket_bases,
        "family",
        args.docket_overall_cap,
        args.docket_prefix_cap,
        family_caps=parse_overrides(args.docket_cap),
    )
    out = materialize_pool(candidates, citations, keep_articles, keep_bge_bases, keep_docket_bases)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(f"mean_candidates_before={candidates.groupby('query_id')['citation'].nunique().mean():.2f}")
    print(f"mean_candidates_after={out.groupby('query_id')['citation'].nunique().mean():.2f}")
    print(out["source"].value_counts().to_string())

    if args.stats_output:
        stats = {
            "articles_kept_mean": keep_articles.groupby("query_id")["citation"].nunique().mean(),
            "bge_bases_kept_mean": keep_bge_bases.groupby("query_id")["base"].nunique().mean(),
            "docket_bases_kept_mean": keep_docket_bases.groupby("query_id")["base"].nunique().mean(),
            "total_unique_mean": out.groupby("query_id")["citation"].nunique().mean(),
        }
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([stats]).to_csv(args.stats_output, index=False)
        print(f"wrote_stats={args.stats_output}")


if __name__ == "__main__":
    main()
