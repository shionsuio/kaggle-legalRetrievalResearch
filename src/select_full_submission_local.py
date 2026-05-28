import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


PROCEDURAL_BGG = {
    "Art. 100 Abs. 1 BGG",
    "Art. 100 Abs. 2 BGG",
    "Art. 100 Abs. 3 BGG",
    "Art. 72 Abs. 2 BGG",
    "Art. 93 Abs. 1 BGG",
    "Art. 74 Abs. 1 BGG",
    "Art. 106 Abs. 2 BGG",
}

SOURCE_WEIGHTS = {
    "v21": 4.0,
    "current": 3.2,
    "semlex13": 2.8,
    "sem13": 2.6,
    "consb": 1.8,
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


def build_text_map(laws: pd.DataFrame, courts: pd.DataFrame, snippet_chars: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in laws.fillna("").itertuples(index=False):
        out[str(row.citation)] = f"{row.citation} {row.title} {str(row.text)[:snippet_chars]}"
    for row in courts.fillna("").itertuples(index=False):
        out.setdefault(str(row.citation), f"{row.citation} {str(row.text)[:snippet_chars]}")
    return out


def allowed_codes_map(categories: pd.DataFrame) -> dict[str, set[str]]:
    top1 = categories[categories["category_rank"].eq(1)].copy()
    out = {}
    for row in top1.itertuples(index=False):
        codes = {part.strip() for part in str(row.codes).split("|") if part.strip()}
        out[row.query_id] = codes
    return out


def top_category_map(categories: pd.DataFrame) -> dict[str, str]:
    top1 = categories[categories["category_rank"].eq(1)][["query_id", "category"]].drop_duplicates("query_id")
    return dict(zip(top1["query_id"], top1["category"]))


def rank_score(rank: int, weight: float) -> float:
    return weight / (5.0 + rank)


def candidate_records(
    query_id: str,
    submissions: dict[str, dict[str, list[str]]],
) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for source, pred_map in submissions.items():
        for rank, citation in enumerate(pred_map.get(query_id, []), 1):
            rec = records.setdefault(
                citation,
                {
                    "citation": citation,
                    "source_scores": 0.0,
                    "best_rank": rank,
                    "sources": [],
                },
            )
            rec["source_scores"] += rank_score(rank, SOURCE_WEIGHTS.get(source, 1.0))
            rec["best_rank"] = min(rec["best_rank"], rank)
            rec["sources"].append(source)
    return records


def text_similarity_scores(query: str, citations: list[str], text_map: dict[str, str]) -> dict[str, float]:
    docs = [text_map.get(citation, citation) for citation in citations]
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    mat = vectorizer.fit_transform([query] + docs)
    scores = (mat[1:] @ mat[0].T).toarray().ravel()
    return {citation: float(score) for citation, score in zip(citations, scores)}


def category_bonus(category: str, citation: str, code: str) -> float:
    if category == "disability_insurance":
        if code in {"ATSG", "IVG"}:
            return 2.8
        if citation_type(citation) in {"bge", "docket"} and (citation.startswith("8C_") or citation.startswith("9C_") or " V " in citation):
            return 2.4
    if category == "pretrial_detention":
        if code in {"StPO", "StGB", "StBOG", "BV"}:
            return 2.4
        if citation_type(citation) in {"bge", "docket"} and (
            citation.startswith("1B_") or citation.startswith("7B_") or " I " in citation or " IV " in citation
        ):
            return 2.0
    if category == "banking_mandate_currency":
        if code in {"OR", "ZPO", "SchKG", "ZGB"}:
            return 2.2
    if category == "contract_tort_damages":
        if code in {"OR", "PrHG", "SVG", "ZGB"}:
            return 2.0
    if category == "property_possession_donation":
        if code in {"ZGB", "IPRG", "OR", "SchKG"}:
            return 1.8
    if category == "foreign_person_status":
        if code in {"IPRG", "ZGB"}:
            return 1.8
    if category == "inheritance_will":
        if code in {"ZGB", "OR"}:
            return 1.8
    if category == "child_custody_support":
        if code in {"ZGB"}:
            return 1.8
    return 0.0


def procedural_penalty(category: str, citation: str, code: str) -> float:
    if citation in PROCEDURAL_BGG:
        if category in {"pretrial_detention", "disability_insurance"}:
            return -0.5
        return -3.0
    if code == "BGG":
        if category in {"pretrial_detention", "disability_insurance"}:
            return -0.1
        return -1.2
    return 0.0


def source_mix_bonus(sources: list[str]) -> float:
    uniq = len(set(sources))
    if uniq >= 4:
        return 1.5
    if uniq == 3:
        return 1.0
    if uniq == 2:
        return 0.4
    return 0.0


def select_query(
    query: str,
    query_id: str,
    category: str,
    allowed_codes: set[str],
    submissions: dict[str, dict[str, list[str]]],
    text_map: dict[str, str],
    output_k: int,
) -> list[str]:
    records = candidate_records(query_id, submissions)
    citations = list(records)
    sims = text_similarity_scores(query, citations, text_map)

    rows = []
    for citation, rec in records.items():
        code = citation_code(citation)
        ctype = citation_type(citation)
        score = rec["source_scores"]
        score += 14.0 * sims.get(citation, 0.0)
        score += source_mix_bonus(rec["sources"])
        score += category_bonus(category, citation, code)
        score += procedural_penalty(category, citation, code)
        if code and code in allowed_codes:
            score += 1.0
        elif code and code not in allowed_codes and code != "BGG":
            score -= 0.6
        if ctype == "bge":
            score += 0.25
        if ctype == "docket":
            score += 0.15
        rows.append(
            {
                "citation": citation,
                "score": score,
                "type": ctype,
                "code": code,
                "best_rank": rec["best_rank"],
            }
        )

    df = pd.DataFrame(rows).sort_values(["score", "best_rank", "citation"], ascending=[False, True, True]).reset_index(drop=True)

    picked: list[str] = []
    seen = set()

    # Keep highest-confidence non-procedural substantive citations first.
    for row in df.itertuples(index=False):
        if row.citation in seen:
            continue
        if row.citation in PROCEDURAL_BGG:
            continue
        picked.append(row.citation)
        seen.add(row.citation)
        if len(picked) >= output_k:
            return picked

    # Then allow the remaining best overall including procedural tails if needed.
    for row in df.itertuples(index=False):
        if row.citation in seen:
            continue
        picked.append(row.citation)
        seen.add(row.citation)
        if len(picked) >= output_k:
            break
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--submission", action="append", default=[], help="NAME=path/to/submission.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--output-k", type=int, default=13)
    parser.add_argument("--snippet-chars", type=int, default=2200)
    args = parser.parse_args()

    submissions = {}
    for raw in args.submission:
        if "=" not in raw:
            raise SystemExit(f"Expected NAME=PATH, got {raw}")
        name, path = raw.split("=", 1)
        df = pd.read_csv(path)
        submissions[name] = {row.query_id: split_preds(row.predicted_citations) for row in df.itertuples(index=False)}

    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories)
    allowed_codes = allowed_codes_map(categories)
    top_category = top_category_map(categories)
    laws = pd.read_csv(args.laws, usecols=["citation", "text", "title"])
    courts = pd.read_csv(args.courts, usecols=["citation", "text"])
    text_map = build_text_map(laws, courts, args.snippet_chars)

    rows = []
    diagnostics = []
    for row in queries.itertuples(index=False):
        query_id = row.query_id
        category = top_category.get(query_id, "")
        picked = select_query(
            query=row.query,
            query_id=query_id,
            category=category,
            allowed_codes=allowed_codes.get(query_id, set()),
            submissions=submissions,
            text_map=text_map,
            output_k=args.output_k,
        )
        rows.append({"query_id": query_id, "predicted_citations": ";".join(picked)})
        diagnostics.append(
            {
                "query_id": query_id,
                "category": category,
                "pred_count": len(picked),
                "tail": "|".join(picked[-3:]),
            }
        )

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    if args.diagnostics:
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(diagnostics).to_csv(args.diagnostics, index=False)
        print(f"wrote_diagnostics={args.diagnostics}")


if __name__ == "__main__":
    main()
