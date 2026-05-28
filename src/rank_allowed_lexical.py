import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from lexical_laws import article_key, canonicalize_citation, extract_citations, normalize_spaces
from rank_stage1_allowed import filter_allowed
from rank_stage1_candidates import build_scores


def citation_type(citation: str) -> str:
    if citation.startswith("Art."):
        return "article"
    if citation.startswith("BGE"):
        return "bge"
    if re.match(r"^[1-9][A-Z]_", citation):
        return "docket"
    return "other"


def court_base(citation: str) -> str:
    bge = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", citation)
    if bge:
        return bge.group(1)
    docket = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", citation)
    if docket:
        return docket.group(1)
    return citation


def load_category_keywords(categories: pd.DataFrame) -> dict[str, str]:
    texts = defaultdict(list)
    for row in categories.itertuples(index=False):
        values = []
        for field in ["category", "codes", "bge_series", "docket_prefixes", "keywords_de"]:
            value = getattr(row, field, "")
            if pd.notna(value) and str(value):
                values.append(str(value).replace("|", " "))
        texts[row.query_id].append(" ".join(values))
    return {qid: " ".join(parts) for qid, parts in texts.items()}


def load_query_explicit(queries: pd.DataFrame) -> dict[str, tuple[set[str], set[str]]]:
    out = {}
    for row in queries.itertuples(index=False):
        cites = {canonicalize_citation(c) for c in extract_citations(row.query)}
        out[row.query_id] = (cites, {article_key(c) for c in cites if article_key(c)})
    return out


def build_article_docs(allowed_scores: pd.DataFrame, laws_path: Path) -> pd.DataFrame:
    article_citations = sorted(set(allowed_scores.loc[allowed_scores["citation"].str.startswith("Art."), "citation"]))
    laws = pd.read_csv(laws_path)
    laws["citation"] = laws["citation"].map(canonicalize_citation)
    laws = laws[laws["citation"].isin(article_citations)].copy()
    laws["doc_text"] = (
        laws["citation"].astype(str)
        + " "
        + laws.get("title", "").fillna("").astype(str)
        + " "
        + laws["text"].fillna("").astype(str).str.slice(0, 2000)
    ).map(normalize_spaces)
    return laws[["citation", "doc_text"]].drop_duplicates("citation")


def build_court_base_docs(allowed_scores: pd.DataFrame, courts_path: Path, max_chars: int, chunksize: int) -> pd.DataFrame:
    needed = sorted(set(allowed_scores.loc[allowed_scores["type"].isin(["bge", "docket"]), "base"]))
    needed_set = set(needed)
    parts: dict[str, list[str]] = defaultdict(list)
    lengths: dict[str, int] = defaultdict(int)

    for chunk in pd.read_csv(courts_path, usecols=["citation", "text"], chunksize=chunksize):
        chunk["citation"] = chunk["citation"].map(canonicalize_citation)
        chunk["base"] = chunk["citation"].map(court_base)
        chunk = chunk[chunk["base"].isin(needed_set)]
        if chunk.empty:
            continue
        for row in chunk.itertuples(index=False):
            remaining = max_chars - lengths[row.base]
            if remaining <= 0:
                continue
            text = normalize_spaces(str(row.text))[:remaining]
            if text:
                parts[row.base].append(text)
                lengths[row.base] += len(text)

    docs = pd.DataFrame(
        {
            "base": list(parts.keys()),
            "doc_text": [" ".join(texts) for texts in parts.values()],
        }
    )
    return docs


def fit_similarity(docs: pd.DataFrame, id_col: str, queries: pd.DataFrame, query_texts: dict[str, str]) -> dict[str, dict[str, float]]:
    if docs.empty:
        return {}
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 6),
        min_df=2,
        max_df=0.4,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(docs["doc_text"].fillna("").astype(str))
    ids = docs[id_col].astype(str).tolist()

    result: dict[str, dict[str, float]] = {}
    for row in queries.itertuples(index=False):
        text = normalize_spaces(f"{row.query} {query_texts.get(row.query_id, '')}")
        qvec = vectorizer.transform([text])
        sim = (matrix @ qvec.T).toarray().ravel()
        result[row.query_id] = {ids[i]: float(sim[i]) for i in np.where(sim > 0)[0]}
    return result


def rerank(
    candidates: pd.DataFrame,
    train: pd.DataFrame,
    queries: pd.DataFrame,
    categories: pd.DataFrame,
    laws_path: Path,
    courts_path: Path,
    article_weight: float,
    court_weight: float,
    explicit_weight: float,
    article_key_weight: float,
    max_court_chars: int,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = build_scores(candidates, train, bm25=None)
    allowed = filter_allowed(scores, categories).copy()
    allowed["type"] = allowed["citation"].map(citation_type)
    allowed["base"] = allowed["citation"].map(court_base)
    allowed["article_key"] = allowed["citation"].map(lambda c: article_key(c) or "")

    query_texts = load_category_keywords(categories)
    explicit_map = load_query_explicit(queries)

    article_docs = build_article_docs(allowed, laws_path)
    court_docs = build_court_base_docs(allowed, courts_path, max_chars=max_court_chars, chunksize=50000)
    article_sim = fit_similarity(article_docs, "citation", queries, query_texts)
    court_sim = fit_similarity(court_docs, "base", queries, query_texts)

    rows = []
    debug_rows = []
    for row in queries.itertuples(index=False):
        qid = row.query_id
        qdf = allowed[allowed["query_id"].eq(qid)].copy()
        explicit_citations, explicit_keys = explicit_map[qid]
        qdf["article_lex"] = qdf["citation"].map(article_sim.get(qid, {})).fillna(0.0)
        qdf["court_lex"] = qdf["base"].map(court_sim.get(qid, {})).fillna(0.0)
        qdf["explicit_bonus"] = qdf["citation"].isin(explicit_citations).astype(float) * explicit_weight
        qdf["article_key_bonus"] = qdf["article_key"].isin(explicit_keys).astype(float) * article_key_weight
        qdf["lex_score"] = article_weight * qdf["article_lex"] + court_weight * qdf["court_lex"]
        qdf["final_score"] = qdf["score"] + qdf["lex_score"] + qdf["explicit_bonus"] + qdf["article_key_bonus"]
        qdf = qdf.sort_values(["final_score", "min_rank", "citation"], ascending=[False, True, True])
        rows.append({"query_id": qid, "predicted_citations": ";".join(qdf.head(top_k)["citation"].tolist())})
        debug_rows.append(qdf.head(100))
    return pd.DataFrame(rows), pd.concat(debug_rows, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--top-k", type=int, default=13)
    parser.add_argument("--article-weight", type=float, default=180.0)
    parser.add_argument("--court-weight", type=float, default=160.0)
    parser.add_argument("--explicit-weight", type=float, default=80.0)
    parser.add_argument("--article-key-weight", type=float, default=35.0)
    parser.add_argument("--max-court-chars", type=int, default=1600)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    train = pd.read_csv(args.train)
    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories)
    submission, scored = rerank(
        candidates,
        train,
        queries,
        categories,
        args.laws,
        args.courts,
        args.article_weight,
        args.court_weight,
        args.explicit_weight,
        args.article_key_weight,
        args.max_court_chars,
        args.top_k,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    if args.scores_output:
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(args.scores_output, index=False)
        print(f"wrote_scores={args.scores_output}")


if __name__ == "__main__":
    main()
