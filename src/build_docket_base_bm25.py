import argparse
import re
from collections import defaultdict
from pathlib import Path

import bm25s
import pandas as pd

from lexical_laws import normalize_spaces


def docket_base(citation: str, prefix: str) -> str | None:
    match = re.match(rf"({re.escape(prefix)}[0-9]+/[0-9]{{4}})", str(citation))
    return match.group(1) if match else None


def load_base_texts(courts_path: Path, prefix: str, max_chars: int, chunksize: int) -> pd.DataFrame:
    parts: dict[str, list[str]] = defaultdict(list)
    lengths: dict[str, int] = defaultdict(int)

    for chunk in pd.read_csv(courts_path, usecols=["citation", "text"], chunksize=chunksize):
        chunk = chunk[chunk["citation"].astype(str).str.startswith(prefix, na=False)]
        if chunk.empty:
            continue
        for row in chunk.itertuples(index=False):
            base = docket_base(row.citation, prefix)
            if not base:
                continue
            remaining = max_chars - lengths[base]
            if remaining <= 0:
                continue
            text = normalize_spaces(str(row.text))[:remaining]
            if text:
                parts[base].append(text)
                lengths[base] += len(text)

    rows = [{"base": base, "text": " ".join(texts)} for base, texts in parts.items()]
    return pd.DataFrame(rows).sort_values("base").reset_index(drop=True)


def build_index(texts: list[str]) -> bm25s.BM25:
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize([t.lower() for t in texts], stopwords="de"))
    return retriever


def query_text(query: str, category_rows: pd.DataFrame | None) -> str:
    text = normalize_spaces(query)
    if category_rows is None or category_rows.empty:
        return text
    extra = " ".join(category_rows["keywords_de"].dropna().astype(str).str.replace("|", " ", regex=False))
    return normalize_spaces(f"{text} {extra}")


def search_bases(
    queries: pd.DataFrame,
    base_docs: pd.DataFrame,
    prefix: str,
    top_k: int,
    categories: pd.DataFrame | None,
) -> pd.DataFrame:
    texts = (base_docs["base"].astype(str) + " " + base_docs["text"].astype(str)).tolist()
    retriever = build_index(texts)
    cat_map = categories.groupby("query_id") if categories is not None else None

    rows = []
    for row in queries.itertuples(index=False):
        cat_rows = cat_map.get_group(row.query_id) if cat_map is not None and row.query_id in cat_map.groups else None
        text = query_text(row.query, cat_rows)
        tokenized = bm25s.tokenize([text.lower()], stopwords="de")
        docs, scores = retriever.retrieve(tokenized, k=top_k)
        for rank, (idx, score) in enumerate(zip(docs[0], scores[0]), 1):
            rows.append(
                {
                    "query_id": row.query_id,
                    "prefix": prefix,
                    "base": str(base_docs.iloc[int(idx)]["base"]),
                    "score": float(score),
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", type=Path)
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--max-chars", type=int, default=4000)
    parser.add_argument("--chunksize", type=int, default=50000)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories) if args.categories else None
    base_docs = load_base_texts(args.courts, args.prefix, args.max_chars, args.chunksize)
    result = search_bases(queries, base_docs, args.prefix, args.top_k, categories)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"bases={len(base_docs)}")
    print(f"wrote={args.output}")
    print(result.groupby('query_id')['base'].nunique().describe().to_string())


if __name__ == "__main__":
    main()
