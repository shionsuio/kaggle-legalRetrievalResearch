import argparse
import math
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from lexical_laws import article_key, canonicalize_citation, extract_citations, normalize_spaces


SOURCE_WEIGHTS = {
    "explicit": 1000.0,
    "semantic": 300.0,
    "article_family": 260.0,
    "cooc_from_exact": 220.0,
    "cooc_from_article": 200.0,
    "code_gold_prior": 90.0,
    "train_knn_gold": 80.0,
    "code_family": 36.0,
    "broad_code_all": 3.5,
    "broad_bge_roman": 3.0,
    "broad_court_prefix": 2.5,
}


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


def court_base(citation: str) -> str:
    bge = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", citation)
    if bge:
        return bge.group(1)
    docket = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", citation)
    if docket:
        return docket.group(1)
    return citation


def split_values(series: pd.Series) -> dict[str, set[str]]:
    out = {}
    for qid, values in series.groupby(level=0):
        items = set()
        for value in values.dropna().astype(str):
            items.update(part for part in value.split("|") if part)
        out[qid] = items
    return out


def load_categories(path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    cats = pd.read_csv(path)
    by_query = cats.set_index("query_id")
    return (
        split_values(by_query["codes"]),
        split_values(by_query["bge_series"]),
        split_values(by_query["docket_prefixes"]),
    )


def aggregate_scores(candidates: pd.DataFrame) -> pd.DataFrame:
    df = candidates.copy()
    df["citation"] = df["citation"].map(canonicalize_citation)
    df["type"] = df["citation"].map(citation_type)
    df["code"] = df["citation"].map(article_code)
    df["series"] = df["citation"].map(bge_series)
    df["prefix"] = df["citation"].map(docket_prefix)
    df["base"] = df["citation"].map(court_base)
    df["source_weight"] = df["source"].map(SOURCE_WEIGHTS).fillna(1.0)
    df["rank_safe"] = df["rank"].clip(lower=1).astype(float)
    df["raw_score"] = df["score"].fillna(0).clip(lower=0).astype(float)
    df["row_score"] = (
        df["source_weight"] / df["rank_safe"].pow(0.5)
        + df["raw_score"].map(math.log1p) * (df["source_weight"] / 12.0)
    )
    grouped = df.groupby(["query_id", "citation"], sort=False)
    out = grouped.agg(
        source_score=("row_score", "sum"),
        source_count=("source", "nunique"),
        min_rank=("rank", "min"),
        type=("type", "first"),
        code=("code", "first"),
        series=("series", "first"),
        prefix=("prefix", "first"),
        base=("base", "first"),
    ).reset_index()
    out["score"] = out["source_score"] + 8.0 * out["source_count"].map(math.log1p)
    return out


def explicit_features(queries: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    out = {}
    for row in queries.itertuples(index=False):
        text = normalize_spaces(row.query)
        cites = [canonicalize_citation(c) for c in extract_citations(text)]
        out[row.query_id] = {
            "citations": set(cites),
            "article_keys": {article_key(c) for c in cites if article_key(c)},
        }
    return out


def score_query_candidates(
    qdf: pd.DataFrame,
    allowed_codes: set[str],
    allowed_bge: set[str],
    allowed_dockets: set[str],
    explicit_citations: set[str],
    explicit_article_keys: set[str],
) -> pd.DataFrame:
    qdf = qdf.copy()
    qdf["allowed_match"] = False
    qdf.loc[qdf["type"].eq("article"), "allowed_match"] = qdf["code"].isin(allowed_codes)
    qdf.loc[qdf["type"].eq("bge"), "allowed_match"] = qdf["series"].isin(allowed_bge)
    qdf.loc[qdf["type"].eq("docket"), "allowed_match"] = qdf["prefix"].isin(allowed_dockets)
    qdf["article_key"] = qdf["citation"].map(lambda c: article_key(c) or "")

    qdf["rank_score"] = 20.0 / qdf["min_rank"].clip(lower=1).pow(0.3)
    qdf["allowed_bonus"] = qdf["allowed_match"].astype(float) * 60.0
    qdf["explicit_bonus"] = qdf["citation"].isin(explicit_citations).astype(float) * 200.0
    qdf["article_key_bonus"] = qdf["article_key"].isin(explicit_article_keys).astype(float) * 70.0
    qdf["out_of_scope_penalty"] = (~qdf["allowed_match"]).astype(float) * 160.0
    qdf["type_bias"] = qdf["type"].map({"article": 18.0, "bge": 10.0, "docket": 8.0}).fillna(0.0)
    qdf["final_score"] = (
        qdf["score"]
        + qdf["rank_score"]
        + qdf["allowed_bonus"]
        + qdf["explicit_bonus"]
        + qdf["article_key_bonus"]
        + qdf["type_bias"]
        - qdf["out_of_scope_penalty"]
    )
    return qdf.sort_values(["final_score", "min_rank", "citation"], ascending=[False, True, True])


def select_articles(qdf: pd.DataFrame, cap: int) -> list[str]:
    if cap <= 0:
        return []
    picked = []
    seen_keys = set()
    for row in qdf[qdf["type"].eq("article")].itertuples(index=False):
        key = row.article_key or row.citation
        if key in seen_keys and len(picked) >= max(2, cap // 2):
            continue
        picked.append(row.citation)
        seen_keys.add(key)
        if len(picked) >= cap:
            break
    return picked


def select_from_bases(qdf: pd.DataFrame, wanted_type: str, base_cap: int, citation_cap: int) -> list[str]:
    part = qdf[qdf["type"].eq(wanted_type)].copy()
    if part.empty or citation_cap <= 0 or base_cap <= 0:
        return []
    base_scores = (
        part.groupby("base", as_index=False)
        .agg(base_score=("final_score", "max"), min_rank=("min_rank", "min"), members=("citation", "nunique"))
        .sort_values(["base_score", "min_rank", "base"], ascending=[False, True, True])
    )
    keep_bases = base_scores.head(base_cap)["base"].tolist()
    picked = []
    for base in keep_bases:
        members = part[part["base"].eq(base)].sort_values(["final_score", "min_rank", "citation"], ascending=[False, True, True])
        take = 2 if citation_cap - len(picked) >= 2 else 1
        picked.extend(members.head(take)["citation"].tolist())
        if len(picked) >= citation_cap:
            break
    return picked[:citation_cap]


def choose_quotas(top_k: int) -> tuple[int, int, int]:
    if top_k <= 13:
        return 5, 4, 4
    if top_k <= 20:
        return 8, 6, 6
    if top_k <= 30:
        return 10, 9, 9
    article = max(10, int(top_k * 0.34))
    bge = max(8, int(top_k * 0.33))
    docket = top_k - article - bge
    return article, bge, docket


def make_submission(candidates: pd.DataFrame, queries: pd.DataFrame, categories: Path, top_k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    codes_map, bge_map, docket_map = load_categories(categories)
    explicit_map = explicit_features(queries)
    agg = aggregate_scores(candidates)

    rows = []
    debug_rows = []
    article_cap, bge_cap, docket_cap = choose_quotas(top_k)
    for row in queries.itertuples(index=False):
        qid = row.query_id
        qdf = agg[agg["query_id"].eq(qid)].copy()
        scored = score_query_candidates(
            qdf,
            codes_map.get(qid, set()),
            bge_map.get(qid, set()),
            docket_map.get(qid, set()),
            explicit_map[qid]["citations"],
            explicit_map[qid]["article_keys"],
        )
        article_pick = select_articles(scored, article_cap)
        bge_pick = select_from_bases(scored, "bge", base_cap=max(2, bge_cap // 2 + 1), citation_cap=bge_cap)
        docket_pick = select_from_bases(scored, "docket", base_cap=max(2, docket_cap // 2 + 1), citation_cap=docket_cap)

        picked = []
        for citation in article_pick + bge_pick + docket_pick:
            if citation not in picked:
                picked.append(citation)
        if len(picked) < top_k:
            for citation in scored["citation"]:
                if citation not in picked:
                    picked.append(citation)
                if len(picked) >= top_k:
                    break

        rows.append({"query_id": qid, "predicted_citations": ";".join(picked[:top_k])})
        debug_rows.append(scored.assign(query_id=qid).head(50))

    return pd.DataFrame(rows), pd.concat(debug_rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--top-k", type=int, default=13)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    queries = pd.read_csv(args.queries)
    submission, scored = make_submission(candidates, queries, args.categories, args.top_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    if args.scores_output:
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.scores_output, index=False)
        print(f"wrote_scores={args.scores_output}")


if __name__ == "__main__":
    main()
