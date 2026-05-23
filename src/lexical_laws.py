import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


ART_RE = re.compile(
    r"\bArt\.?\s*\d+[a-zA-Z]*"
    r"(?:\s+Abs\.?\s*\d+[a-zA-Z]*)?"
    r"(?:\s+lit\.?\s*[a-z])?"
    r"(?:\s+[A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})?"
)
BGE_RE = re.compile(r"\bBGE\s+\d+\s+[IVX]+\s+\d+(?:\s+E\.\s*[\d.a-z]+)?")
DOCKET_RE = re.compile(r"\b[1-9][A-Z]_[0-9]+/[0-9]{4}(?:\s+E\.\s*[\d.a-z]+)?")


def normalize_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\u2011", "-").replace("\u2011", "-")).strip()


def canonicalize_citation(value: str) -> str:
    value = normalize_spaces(value).rstrip(".,;:")
    value = re.sub(r"\bCO$", "OR", value)
    return value


def is_complete_citation(value: str) -> bool:
    value = canonicalize_citation(value)
    if BGE_RE.fullmatch(value) or DOCKET_RE.fullmatch(value):
        return True
    if not value.startswith("Art."):
        return False
    return bool(re.search(r"\s[A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,}$", value))


def parse_citations(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [canonicalize_citation(part) for part in str(value).split(";") if part.strip()]


def extract_citations(text: str) -> list[str]:
    hits = []
    for pattern in (ART_RE, BGE_RE, DOCKET_RE):
        hits.extend(canonicalize_citation(match.group(0)) for match in pattern.finditer(text or ""))
    return [hit for hit in dict.fromkeys(hits) if is_complete_citation(hit)]


def article_key(citation: str) -> str | None:
    match = re.match(r"Art\.?\s*(\d+[a-zA-Z]*)", citation)
    if not match:
        return None
    law = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", citation)
    return f"Art. {match.group(1)} {law.group(1)}" if law else f"Art. {match.group(1)}"


def build_cooccurrence(train: pd.DataFrame) -> dict[str, Counter]:
    co = defaultdict(Counter)
    for citations in train["gold_citations"].map(parse_citations):
        uniq = list(dict.fromkeys(citations))
        for source in uniq:
            source_keys = {source}
            key = article_key(source)
            if key:
                source_keys.add(key)
            for source_key in source_keys:
                for target in uniq:
                    if target != source:
                        co[source_key][target] += 1
    return co


def add_score(scores: dict[str, float], citation: str, value: float) -> None:
    if citation:
        scores[citation] = scores.get(citation, 0.0) + value


def retrieve_laws(
    queries: pd.DataFrame,
    laws: pd.DataFrame,
    train: pd.DataFrame,
    top_k: int,
    law_docs: int,
) -> pd.DataFrame:
    laws = laws.fillna("")
    law_text = (
        laws["citation"].astype(str)
        + " "
        + laws.get("title", "").astype(str)
        + " "
        + laws["text"].astype(str).str.slice(0, 3000)
    )

    print(f"fitting char tfidf on laws: docs={len(laws)}")
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 6),
        min_df=2,
        max_df=0.35,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    law_matrix = char_vec.fit_transform(law_text)
    print(f"law_matrix={law_matrix.shape} nnz={law_matrix.nnz}")

    co = build_cooccurrence(train)
    valid_law_citations = set(laws["citation"].astype(str))
    by_article_key = defaultdict(list)
    for citation in laws["citation"].astype(str):
        key = article_key(citation)
        if key:
            by_article_key[key].append(citation)

    rows = []
    for row in queries.itertuples(index=False):
        qid = row.query_id
        query = normalize_spaces(row.query)
        scores: dict[str, float] = {}

        explicit = extract_citations(query)
        for citation in explicit:
            add_score(scores, citation, 100.0)
            key = article_key(citation)
            if key:
                for exact_law in by_article_key.get(key, [])[:20]:
                    add_score(scores, exact_law, 40.0)
                for target, count in co.get(key, Counter()).most_common(30):
                    add_score(scores, target, 8.0 * np.log1p(count))
            for target, count in co.get(citation, Counter()).most_common(30):
                add_score(scores, target, 10.0 * np.log1p(count))

        q_vec = char_vec.transform([query])
        sim = (law_matrix @ q_vec.T).toarray().ravel()
        n = min(law_docs, len(sim))
        if n:
            idx = np.argpartition(sim, -n)[-n:]
            idx = idx[np.argsort(sim[idx])[::-1]]
            for rank, doc_idx in enumerate(idx, 1):
                if sim[doc_idx] <= 0:
                    continue
                citation = str(laws.iloc[doc_idx]["citation"])
                add_score(scores, citation, float(sim[doc_idx]) * 20.0 + 2.0 / rank)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        predictions = [citation for citation, _ in ranked[:top_k]]

        rows.append(
            {
                "query_id": qid,
                "predicted_citations": ";".join(predictions),
                "n_explicit": len(explicit),
                "n_candidates": len(scores),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=13)
    parser.add_argument("--law-docs", type=int, default=80)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    laws = pd.read_csv(args.laws)
    train = pd.read_csv(args.train)
    submission = retrieve_laws(queries, laws, train, args.top_k, args.law_docs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission[["query_id", "predicted_citations"]].to_csv(args.output, index=False)
    diagnostics = args.output.with_suffix(".diagnostics.csv")
    submission.to_csv(diagnostics, index=False)
    print(f"wrote={args.output}")
    print(f"wrote_diagnostics={diagnostics}")


if __name__ == "__main__":
    main()
