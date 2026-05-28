import argparse
import json
import re
from pathlib import Path

import pandas as pd


def court_base(citation: str) -> str:
    bge = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", str(citation))
    if bge:
        return bge.group(1)
    docket = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", str(citation))
    if docket:
        return docket.group(1)
    return str(citation)


def normalize_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\u2011", "-")).strip()


def build_base_snippets(courts: pd.DataFrame, needed_bases: set[str], snippet_chars: int) -> dict[str, str]:
    df = courts.copy()
    df["base"] = df["citation"].map(court_base)
    df = df[df["base"].isin(needed_bases)]
    snippets = {}
    for row in df.itertuples(index=False):
        base = row.base
        if base in snippets:
            continue
        text = normalize_spaces(getattr(row, "text", ""))
        if text:
            snippets[base] = text[:snippet_chars]
    return snippets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--jsonl-output", type=Path, required=True)
    parser.add_argument("--candidate-bases", type=int, default=120)
    parser.add_argument("--kept-articles", type=int, default=5)
    parser.add_argument("--kept-courts", type=int, default=8)
    parser.add_argument("--snippet-chars", type=int, default=900)
    args = parser.parse_args()

    scores = pd.read_csv(args.scores, low_memory=False)
    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories)
    courts = pd.read_csv(args.courts)

    top1 = categories[categories["category_rank"].eq(1)][["query_id", "category"]].drop_duplicates("query_id")
    pretrial_ids = set(top1[top1["category"].eq("pretrial_detention")]["query_id"])
    query_map = dict(zip(queries["query_id"], queries["query"]))

    rows = []
    payloads = []
    needed_bases: set[str] = set()

    for query_id in sorted(pretrial_ids):
        qdf = scores[scores["query_id"].eq(query_id)].copy()
        if qdf.empty:
            continue

        articles = qdf[qdf["type"].eq("article")].sort_values(["score", "min_rank", "citation"], ascending=[False, True, True])
        courts_df = qdf[qdf["type"].isin(["bge", "docket"])].copy()
        courts_df["base"] = courts_df["citation"].map(court_base)

        base_scores = (
            courts_df.groupby(["base", "type"], sort=False)
            .agg(
                best_score=("score", "max"),
                best_rank=("min_rank", "min"),
                n_citations=("citation", "nunique"),
                examples=("citation", lambda s: list(dict.fromkeys(map(str, s)))[:5]),
            )
            .reset_index()
            .sort_values(["best_score", "best_rank", "base"], ascending=[False, True, True])
        )

        kept_articles = articles.head(args.kept_articles)[["citation", "score", "min_rank"]].to_dict("records")
        kept_courts = base_scores.head(args.kept_courts).copy()
        candidate_bases = base_scores.head(args.candidate_bases).copy()

        kept_base_set = set(kept_courts["base"])
        needed_bases.update(candidate_bases["base"])

        rows.append(
            {
                "query_id": query_id,
                "n_article_kept": len(kept_articles),
                "n_court_kept": len(kept_courts),
                "n_candidate_bases": len(candidate_bases),
                "top_court_bases": "|".join(kept_courts["base"].astype(str).tolist()),
            }
        )
        payloads.append(
            {
                "query_id": query_id,
                "query": query_map.get(query_id, ""),
                "category": "pretrial_detention",
                "article_context": kept_articles,
                "kept_court_bases": kept_courts.to_dict("records"),
                "candidate_court_bases": candidate_bases[~candidate_bases["base"].isin(kept_base_set)].to_dict("records"),
            }
        )

    snippets = build_base_snippets(courts, needed_bases, args.snippet_chars)

    for payload in payloads:
        for key in ["kept_court_bases", "candidate_court_bases"]:
            enriched = []
            for row in payload[key]:
                row = dict(row)
                row["snippet"] = snippets.get(str(row["base"]), "")
                enriched.append(row)
            payload[key] = enriched

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.summary_output, index=False)

    args.jsonl_output.parent.mkdir(parents=True, exist_ok=True)
    with args.jsonl_output.open("w", encoding="utf-8") as fh:
        for payload in payloads:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print(f"wrote_summary={args.summary_output}")
    print(f"wrote_jsonl={args.jsonl_output}")
    print(f"queries={len(payloads)} needed_bases={len(needed_bases)}")


if __name__ == "__main__":
    main()
