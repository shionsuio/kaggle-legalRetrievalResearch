import argparse
import json
import re
from pathlib import Path

import pandas as pd


PROCEDURAL_BGG = {
    "Art. 100 Abs. 1 BGG",
    "Art. 100 Abs. 2 BGG",
    "Art. 100 Abs. 3 BGG",
    "Art. 72 Abs. 2 BGG",
    "Art. 93 Abs. 1 BGG",
    "Art. 74 Abs. 1 BGG",
    "Art. 106 Abs. 2 BGG",
}


def split_preds(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def citation_type(citation: str) -> str:
    if citation.startswith("Art."):
        return "article"
    if citation.startswith("BGE"):
        return "bge"
    if re.match(r"^[1-9][A-Z]_", citation):
        return "docket"
    return "other"


def citation_code(citation: str) -> str:
    match = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", str(citation))
    return match.group(1) if match else ""


def load_submission(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path)
    return {row.query_id: split_preds(row.predicted_citations) for row in df.itertuples(index=False)}


def build_text_map(laws: pd.DataFrame, courts: pd.DataFrame, snippet_chars: int) -> dict[str, str]:
    text_map: dict[str, str] = {}
    for row in laws.fillna("").itertuples(index=False):
        text_map[str(row.citation)] = f"{row.citation} {row.title} {str(row.text)[:snippet_chars]}"
    for row in courts.fillna("").itertuples(index=False):
        text_map.setdefault(str(row.citation), f"{row.citation} {str(row.text)[:snippet_chars]}")
    return text_map


def category_allows_procedural_bgg(category: str) -> bool:
    return category in {"pretrial_detention", "disability_insurance"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", action="append", default=[], help="NAME=path/to/submission.csv")
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--base-lock", type=int, default=10)
    parser.add_argument("--candidate-cap", type=int, default=28)
    parser.add_argument("--snippet-chars", type=int, default=2200)
    args = parser.parse_args()

    base = load_submission(args.base)
    extras = {}
    for raw in args.extra:
        if "=" not in raw:
            raise SystemExit(f"Expected NAME=PATH for --extra, got: {raw}")
        name, path = raw.split("=", 1)
        extras[name] = load_submission(Path(path))

    queries = pd.read_csv(args.queries)
    top1 = (
        pd.read_csv(args.categories)
        .query("category_rank == 1")[["query_id", "category"]]
        .drop_duplicates("query_id")
    )
    cat_map = dict(zip(top1["query_id"], top1["category"]))
    laws = pd.read_csv(args.laws, usecols=["citation", "text", "title"])
    courts = pd.read_csv(args.courts, usecols=["citation", "text"])
    text_map = build_text_map(laws, courts, args.snippet_chars)

    payload_rows = []
    summary_rows = []

    for row in queries.itertuples(index=False):
        query_id = row.query_id
        category = cat_map.get(query_id, "")
        base_preds = base.get(query_id, [])
        locked = list(base_preds[: args.base_lock])
        seen = set(locked)
        candidates = []

        for rank, citation in enumerate(base_preds[args.base_lock :], args.base_lock + 1):
            if citation in text_map and citation not in seen:
                candidates.append(
                    {
                        "citation": citation,
                        "source": "base_tail",
                        "base_rank": rank,
                        "type": citation_type(citation),
                        "code": citation_code(citation),
                        "text": text_map[citation],
                    }
                )
                seen.add(citation)

        for name, submission in extras.items():
            for rank, citation in enumerate(submission.get(query_id, []), 1):
                if citation in seen or citation not in text_map:
                    continue
                if citation in PROCEDURAL_BGG and not category_allows_procedural_bgg(category):
                    continue
                candidates.append(
                    {
                        "citation": citation,
                        "source": name,
                        "source_rank": rank,
                        "type": citation_type(citation),
                        "code": citation_code(citation),
                        "text": text_map[citation],
                    }
                )
                seen.add(citation)
                if len(candidates) >= args.candidate_cap:
                    break
            if len(candidates) >= args.candidate_cap:
                break

        payload_rows.append(
            {
                "query_id": query_id,
                "query": row.query,
                "category": category,
                "locked_predictions": locked,
                "candidate_citations": candidates,
                "target_total": 13,
            }
        )
        summary_rows.append(
            {
                "query_id": query_id,
                "category": category,
                "locked_n": len(locked),
                "candidate_n": len(candidates),
                "candidate_sources": "|".join(dict.fromkeys(item["source"] for item in candidates)),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in payload_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(args.summary, index=False)
    print(f"wrote_jsonl={args.output}")
    print(f"wrote_summary={args.summary}")


if __name__ == "__main__":
    main()
