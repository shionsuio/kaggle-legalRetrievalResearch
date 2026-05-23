import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from lexical_laws import (
    article_key,
    build_cooccurrence,
    canonicalize_citation,
    extract_citations,
    is_complete_citation,
    normalize_spaces,
)


def suspicious_numeric_law(citation: str) -> bool:
    return bool(re.search(r"\bArt\.?\s+\d+[a-zA-Z]*(?:\s+Abs\.?\s*\d+[a-zA-Z]*)?\s+\d{3}[.\d]*\b", citation))


def law_scores_for_queries(test: pd.DataFrame, laws: pd.DataFrame, law_docs: int) -> dict[str, dict[str, float]]:
    laws = laws.fillna("")
    law_text = (
        laws["citation"].astype(str)
        + " "
        + laws.get("title", "").astype(str)
        + " "
        + laws["text"].astype(str).str.slice(0, 3000)
    )
    print(f"fitting char tfidf on laws: docs={len(laws)}")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 6),
        min_df=2,
        max_df=0.35,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(law_text)
    print(f"law_matrix={matrix.shape} nnz={matrix.nnz}")

    result: dict[str, dict[str, float]] = {}
    citations = laws["citation"].astype(str).to_numpy()
    for row in test.itertuples(index=False):
        q_vec = vectorizer.transform([normalize_spaces(row.query)])
        sim = (matrix @ q_vec.T).toarray().ravel()
        n = min(law_docs, len(sim))
        idx = np.argpartition(sim, -n)[-n:]
        idx = idx[np.argsort(sim[idx])[::-1]]
        scores = {}
        for rank, doc_idx in enumerate(idx, 1):
            if sim[doc_idx] <= 0:
                continue
            scores[citations[doc_idx]] = max(scores.get(citations[doc_idx], 0.0), float(sim[doc_idx]) + 0.01 / rank)
        result[row.query_id] = scores
    return result


def rerank(
    candidates: pd.DataFrame,
    test: pd.DataFrame,
    train: pd.DataFrame,
    laws: pd.DataFrame,
    top_k: int,
    law_docs: int,
    output_scores: Path | None,
) -> pd.DataFrame:
    candidates = candidates.copy()
    candidates["citation"] = candidates["citation"].map(canonicalize_citation)
    candidates = candidates[candidates["citation"].map(is_complete_citation)]
    candidates = candidates.drop_duplicates(["query_id", "citation"], keep="first")
    candidates["order_no"] = range(len(candidates))
    co = build_cooccurrence(train)
    law_scores = law_scores_for_queries(test, laws, law_docs)

    rows = []
    score_rows = []
    for row in test.itertuples(index=False):
        qid = row.query_id
        query = normalize_spaces(row.query)
        explicit = extract_citations(query)
        explicit_set = set(explicit)
        explicit_keys = {article_key(c) for c in explicit if article_key(c)}

        q_candidates = candidates[candidates["query_id"] == qid].copy()
        pool = {}
        for cand in q_candidates.itertuples(index=False):
            pool[cand.citation] = {
                "citation": cand.citation,
                "confidence": float(cand.confidence),
                "order": int(cand.order_no),
                "source": "semantic",
            }

        # Add explicit citations and train co-occurrence even if Claude did not emit them.
        for citation in explicit:
            pool.setdefault(citation, {"citation": citation, "confidence": 0.0, "order": 10**9, "source": "explicit"})
            for target, count in co.get(citation, Counter()).most_common(25):
                pool.setdefault(target, {"citation": target, "confidence": 0.0, "order": 10**9, "source": "cooc"})
                pool[target]["cooc"] = max(pool[target].get("cooc", 0.0), np.log1p(count))
            key = article_key(citation)
            if key:
                for target, count in co.get(key, Counter()).most_common(25):
                    pool.setdefault(target, {"citation": target, "confidence": 0.0, "order": 10**9, "source": "cooc_key"})
                    pool[target]["cooc"] = max(pool[target].get("cooc", 0.0), np.log1p(count))

        scored = []
        q_law_scores = law_scores.get(qid, {})
        for citation, item in pool.items():
            key = article_key(citation)
            score = 100.0 * item.get("confidence", 0.0)
            score += 45.0 if citation in explicit_set else 0.0
            score += 16.0 if key and key in explicit_keys else 0.0
            score += 35.0 * q_law_scores.get(citation, 0.0)
            score += 5.0 * item.get("cooc", 0.0)
            if suspicious_numeric_law(citation):
                score -= 40.0

            scored.append((citation, score, item.get("confidence", 0.0), q_law_scores.get(citation, 0.0), item.get("cooc", 0.0), item["order"]))

        scored.sort(key=lambda x: (-x[1], -x[2], x[5], x[0]))
        predictions = [citation for citation, *_ in scored[:top_k]]
        rows.append({"query_id": qid, "predicted_citations": ";".join(predictions)})
        score_rows.extend(
            {
                "query_id": qid,
                "rank": rank,
                "citation": citation,
                "score": score,
                "confidence": conf,
                "law_score": law_score,
                "cooc": cooc,
            }
            for rank, (citation, score, conf, law_score, cooc, _) in enumerate(scored[:50], 1)
        )

    if output_scores:
        pd.DataFrame(score_rows).to_csv(output_scores, index=False)
        print(f"wrote_scores={output_scores}")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, default=Path("external/legal-ir-semantic-citations-v1/semantic_citations.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--top-k", type=int, default=13)
    parser.add_argument("--law-docs", type=int, default=80)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    test = pd.read_csv(args.test)
    train = pd.read_csv(args.train)
    laws = pd.read_csv(args.laws)
    submission = rerank(candidates, test, train, laws, args.top_k, args.law_docs, args.scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
