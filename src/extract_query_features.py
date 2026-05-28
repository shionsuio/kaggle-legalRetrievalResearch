import argparse
import re
from pathlib import Path

import pandas as pd

from legal_categories import CATEGORY_RULES


ARTICLE_RE = re.compile(
    r"\bArt\.?\s*(\d+[a-zA-Z]*)"
    r"(?:\s+Abs\.?\s*([0-9]+[a-zA-Z]*))?"
    r"(?:\s+lit\.?\s*([a-z]))?"
    r"(?:\s+([A-Z][A-Za-z0-9./-]{1,}))?"
)
BGE_RE = re.compile(r"\bBGE\s+\d+\s+[IVX]+\s+\d+(?:\s+E\.\s*[\d.a-z]+)?")
DOCKET_RE = re.compile(r"\b[1-9][A-Z]_[0-9]+/[0-9]{4}(?:\s+E\.\s*[\d.a-z]+)?")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z-]{2,}")
STOPWORDS = {
    "about", "after", "again", "against", "alleged", "allegedly", "already", "also", "and", "any",
    "are", "arguing", "argues", "around", "because", "been", "before", "between", "brief", "claim",
    "claimant", "could", "dated", "does", "early", "essentially", "even", "fact", "facts", "from",
    "given", "have", "having", "into", "just", "late", "lawfully", "most", "notes", "notably", "now",
    "offenses", "only", "other", "over", "pending", "person", "question", "required", "several", "short",
    "should", "since", "state", "still", "such", "than", "that", "their", "them", "therefore", "these",
    "they", "this", "those", "through", "under", "usual", "very", "what", "when", "where", "which",
    "while", "with", "within", "would",
}
PROCEDURE_TERMS = {
    "appeal", "complaint", "custody", "detention", "evidence", "extension", "hearing", "indictment",
    "investigation", "jurisdiction", "liability", "proportionality", "remand", "relief", "review",
    "sentence", "suspicion", "witness",
}


def known_codes() -> list[str]:
    codes = set()
    for rule in CATEGORY_RULES:
        codes.update(rule.codes)
    return sorted(codes)


KNOWN_CODES = known_codes()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def split_pipe(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split("|") if part.strip()]


def extract_explicit_articles(query: str) -> list[str]:
    query = normalize_space(query)
    hits = []
    for match in ARTICLE_RE.finditer(query):
        art_no, abs_no, lit_no, code = match.groups()
        if code not in KNOWN_CODES and not abs_no and not lit_no:
            continue
        parts = [f"Art. {art_no}"]
        if abs_no:
            parts.append(f"Abs. {abs_no}")
        if lit_no:
            parts.append(f"lit. {lit_no}")
        if code and code in KNOWN_CODES:
            parts.append(code)
        hits.append(" ".join(parts))
    return list(dict.fromkeys(hits))


def extract_codes(query: str) -> list[str]:
    text = query
    hits = []
    for code in KNOWN_CODES:
        if code == "OR":
            pattern = r"(?<![A-Za-z0-9])OR(?![A-Za-z0-9])"
        else:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])"
        if re.search(pattern, text):
            hits.append(code)
    return hits


def extract_terms(query: str, category_hits: list[str]) -> tuple[list[str], list[str]]:
    text = query.lower()
    issue_terms = []
    procedure_terms = []
    seen = set()

    for hit in category_hits:
        norm = hit.lower()
        if norm in seen:
            continue
        seen.add(norm)
        if any(token in norm for token in PROCEDURE_TERMS):
            procedure_terms.append(hit)
        else:
            issue_terms.append(hit)

    for token in TOKEN_RE.findall(text):
        if token in STOPWORDS or len(token) < 4:
            continue
        if token in PROCEDURE_TERMS:
            if token not in procedure_terms:
                procedure_terms.append(token)
        elif token not in issue_terms:
            issue_terms.append(token)

    return issue_terms[:30], procedure_terms[:15]


def build_feature_rows(queries: pd.DataFrame, categories: pd.DataFrame) -> pd.DataFrame:
    cat_group = categories.groupby("query_id", sort=False)
    rows = []
    for row in queries.itertuples(index=False):
        cat_rows = cat_group.get_group(row.query_id) if row.query_id in cat_group.groups else pd.DataFrame()
        primary = ""
        category_names = []
        category_hits = []
        keywords_de = []
        allowed_codes = []
        if not cat_rows.empty:
            cat_rows = cat_rows.sort_values(["category_rank", "category"], ascending=[True, True])
            primary = str(cat_rows.iloc[0]["category"])
            for crow in cat_rows.itertuples(index=False):
                category_names.append(str(crow.category))
                category_hits.extend(split_pipe(crow.hits))
                keywords_de.extend(split_pipe(crow.keywords_de))
                allowed_codes.extend(split_pipe(crow.codes))

        explicit_articles = extract_explicit_articles(row.query)
        explicit_codes = extract_codes(row.query)
        issue_terms, procedure_terms = extract_terms(row.query, category_hits)

        search_terms = []
        search_terms.extend(explicit_articles)
        search_terms.extend(explicit_codes)
        search_terms.extend(issue_terms[:12])
        search_terms.extend(procedure_terms[:8])
        search_terms.extend(keywords_de)
        search_terms.extend([primary.replace("_", " ")] if primary else [])
        search_text = " ".join(search_terms)

        rows.append(
            {
                "query_id": row.query_id,
                "primary_category": primary,
                "categories": "|".join(dict.fromkeys(category_names)),
                "explicit_articles": "|".join(explicit_articles),
                "explicit_codes": "|".join(dict.fromkeys(explicit_codes)),
                "allowed_codes": "|".join(dict.fromkeys(allowed_codes)),
                "issue_terms": "|".join(issue_terms),
                "procedure_terms": "|".join(procedure_terms),
                "keywords_de": "|".join(dict.fromkeys(keywords_de)),
                "search_text": normalize_space(search_text),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories)
    out = build_feature_rows(queries, categories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
