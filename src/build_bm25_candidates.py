import argparse
import re
from pathlib import Path

import bm25s
import pandas as pd

from lexical_laws import canonicalize_citation, is_complete_citation, normalize_spaces


GLOSSARY = {
    "pre-trial detention": "Untersuchungshaft Haft Kollusionsgefahr",
    "risk of collusion": "Kollusionsgefahr Verdunkelungsgefahr",
    "proportionality": "Verhältnismässigkeit",
    "invalidity insurance": "Invalidenversicherung IVG Invalidität",
    "disability": "Invalidität Arbeitsunfähigkeit Erwerbsunfähigkeit",
    "will": "Testament letztwillige Verfügung Erblasser",
    "inheritance": "Erbschaft Erbrecht",
    "child support": "Unterhalt Kindesunterhalt",
    "custody": "Obhut Sorgerecht",
    "divorce": "Scheidung",
    "damages": "Schadenersatz Genugtuung Schaden",
    "contract": "Vertrag Werkvertrag Auftrag",
    "gross negligence": "grobe Fahrlässigkeit",
    "limitation": "Verjährung",
    "prescribed": "verjährt Verjährung",
    "provisional measures": "vorsorgliche Massnahmen",
    "interim relief": "vorsorgliche Massnahmen",
    "standing": "Legitimation Beschwerdelegitimation",
    "right to be heard": "rechtliches Gehör",
    "arbitrary": "Willkür willkürlich",
    "debt enforcement": "SchKG Betreibung Konkurs",
}


def expand_query(query: str) -> str:
    text = normalize_spaces(query)
    low = text.lower()
    additions = [value for key, value in GLOSSARY.items() if key in low]
    codes = re.findall(r"\b[A-Z][A-Za-z0-9]{1,}\b", text)
    return " ".join([text, *additions, *codes])


def normalize_court_citation(citation: str) -> str:
    citation = canonicalize_citation(citation)
    citation = re.sub(r"\s+\d{2}\.\d{2}\.\d{4}$", "", citation)
    return citation


def build_index(texts: list[str]) -> bm25s.BM25:
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize([t.lower() for t in texts], stopwords="de"))
    return retriever


def search(retriever: bm25s.BM25, query: str, top_k: int) -> list[tuple[int, float]]:
    tokenized = bm25s.tokenize([query.lower()], stopwords="de")
    docs, scores = retriever.retrieve(tokenized, k=top_k)
    return [(int(docs[0][i]), float(scores[0][i])) for i in range(len(docs[0]))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-laws", type=int, default=500)
    parser.add_argument("--top-courts", type=int, default=1000)
    parser.add_argument("--truncate", type=int, default=3000)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    rows = []

    print("loading laws")
    laws = pd.read_csv(args.laws).fillna("")
    law_texts = (
        laws["citation"].astype(str)
        + " "
        + laws.get("title", "").astype(str)
        + " "
        + laws["text"].astype(str).str.slice(0, args.truncate)
    ).tolist()
    print(f"index laws docs={len(law_texts)}")
    law_index = build_index(law_texts)

    for q in queries.itertuples(index=False):
        query = expand_query(q.query)
        for rank, (idx, score) in enumerate(search(law_index, query, args.top_laws), 1):
            citation = canonicalize_citation(str(laws.iloc[idx]["citation"]))
            if is_complete_citation(citation):
                rows.append({"query_id": q.query_id, "citation": citation, "source": "bm25_laws", "score": score, "rank": rank})

    del law_index, laws, law_texts

    print("loading courts")
    courts = pd.read_csv(args.courts, usecols=["citation", "text"]).fillna("")
    court_citations = courts["citation"].map(normalize_court_citation).tolist()
    court_texts = (
        courts["citation"].astype(str)
        + " "
        + courts["text"].astype(str).str.slice(0, args.truncate)
    ).tolist()
    print(f"index courts docs={len(court_texts)}")
    court_index = build_index(court_texts)

    for q in queries.itertuples(index=False):
        query = expand_query(q.query)
        for rank, (idx, score) in enumerate(search(court_index, query, args.top_courts), 1):
            citation = court_citations[idx]
            if citation:
                rows.append({"query_id": q.query_id, "citation": citation, "source": "bm25_courts", "score": score, "rank": rank})

    out = pd.DataFrame(rows).drop_duplicates(["query_id", "citation", "source"], keep="first")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(f"rows={len(out)} queries={out['query_id'].nunique()} mean_candidates={out.groupby('query_id')['citation'].nunique().mean():.2f}")
    print(out["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
