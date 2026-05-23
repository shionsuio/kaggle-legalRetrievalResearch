import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from lexical_laws import (
    ART_RE,
    BGE_RE,
    DOCKET_RE,
    article_key,
    canonicalize_citation,
    is_complete_citation,
    normalize_spaces,
    parse_citations,
)


def add_candidate(rows: list[dict], qid: str, citation: str, source: str, score: float, rank: int) -> None:
    citation = canonicalize_citation(citation)
    if citation and is_complete_citation(citation):
        rows.append({"query_id": qid, "citation": citation, "source": source, "score": score, "rank": rank})


def build_valid_indexes(
    laws: pd.DataFrame, courts: pd.DataFrame
) -> tuple[
    set[str],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    valid = set(laws["citation"].dropna().map(canonicalize_citation))
    valid |= set(courts["citation"].dropna().map(canonicalize_citation))

    by_article = defaultdict(list)
    by_code = defaultdict(list)
    bge_base = defaultdict(list)
    court_prefix = defaultdict(list)
    bge_roman = defaultdict(list)

    for citation in laws["citation"].dropna().map(canonicalize_citation):
        key = article_key(citation)
        if key:
            by_article[key].append(citation)
        code = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", citation)
        if code:
            by_code[code.group(1)].append(citation)

    for citation in courts["citation"].dropna().map(canonicalize_citation):
        match = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", citation)
        if match:
            bge_base[match.group(1)].append(citation)
        roman_match = re.match(r"BGE\s+\d+\s+([IVX]+)\s+\d+", citation)
        if roman_match:
            bge_roman[roman_match.group(1)].append(citation)
        prefix_match = re.match(r"([1-9][A-Z]_)", citation)
        if prefix_match:
            court_prefix[prefix_match.group(1)].append(citation)

    return valid, by_article, by_code, bge_base, court_prefix, bge_roman


def build_gold_cooccurrence(train: pd.DataFrame) -> dict[str, Counter]:
    co = defaultdict(Counter)
    for citations in train["gold_citations"].map(parse_citations):
        uniq = list(dict.fromkeys(citations))
        keys = []
        for citation in uniq:
            keys.append(citation)
            key = article_key(citation)
            if key:
                keys.append(key)
        for key in keys:
            for target in uniq:
                if target != key:
                    co[key][target] += 1
    return co


def query_codes(query: str) -> set[str]:
    return set(re.findall(r"\b[A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,}\b", query))


def infer_broad_targets(query: str) -> tuple[set[str], set[str], set[str]]:
    text = query.lower()
    codes = set(query_codes(query))
    prefixes: set[str] = set()
    romans: set[str] = set()

    def any_term(*terms: str) -> bool:
        return any(term in text for term in terms)

    if any_term("pre-trial", "detention", "collusion", "flight risk", "remand", "accused"):
        codes |= {"StPO", "StGB", "BGG", "StBOG", "BV"}
        prefixes |= {"1B_", "7B_"}
        romans |= {"I", "IV"}

    if any_term("disability", "vocational", "insurance", "job-seeking", "work capacity"):
        codes |= {"ATSG", "IVG", "BGG"}
        prefixes |= {"8C_", "9C_"}
        romans |= {"V"}

    if any_term("custody", "visitation", "parent", "children", "child support", "maintenance"):
        codes |= {"ZGB", "BGG"}
        prefixes |= {"5A_"}
        romans |= {"III"}

    if any_term("will", "estate", "heir", "inheritance", "testament"):
        codes |= {"ZGB", "OR", "BGG"}
        prefixes |= {"5A_"}
        romans |= {"III"}

    if any_term("town council", "public interests", "disloyal management", "municipal", "criminal"):
        codes |= {"StGB", "StPO", "BGG"}
        prefixes |= {"6B_"}
        romans |= {"IV", "III"}

    if any_term("contract", "damages", "bank", "portfolio", "mandate", "gross negligence", "installer", "reservoir"):
        codes |= {"OR", "ZPO", "BGG", "ZGB"}
        prefixes |= {"4A_"}
        romans |= {"III"}

    if any_term("installer", "reservoir", "burner", "federal authorization", "fire"):
        romans |= {"IV"}

    if any_term("wrong currency", "currency", "swiss francs", "euro account", "debits"):
        codes |= {"SchKG"}

    if any_term("property", "donated", "donation", "title", "partner", "timepiece", "chronometer"):
        codes |= {"ZGB", "OR", "IPRG", "StGB", "BGG"}
        prefixes |= {"5A_", "4A_"}
        romans |= {"III"}

    if any_term("national", "born", "foreign", "peruvian", "belize"):
        codes |= {"ZGB", "IPRG", "BGG"}
        prefixes |= {"2C_"}
        romans |= {"II", "III"}

    if "Art. 100 Abs. 1 BGG" not in query:
        codes.add("BGG")

    return codes, prefixes, romans


def extract_explicit(query: str) -> list[str]:
    hits = []
    for pattern in (ART_RE, BGE_RE, DOCKET_RE):
        hits.extend(canonicalize_citation(match.group(0)) for match in pattern.finditer(query))
    return [hit for hit in dict.fromkeys(hits) if is_complete_citation(hit)]


def fit_query_knn(train: pd.DataFrame, target: pd.DataFrame, top_n: int) -> dict[str, list[tuple[int, float]]]:
    vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.9,
        sublinear_tf=True,
        norm="l2",
    )
    train_matrix = vectorizer.fit_transform(train["query"].fillna("").map(normalize_spaces))
    target_matrix = vectorizer.transform(target["query"].fillna("").map(normalize_spaces))
    sims = target_matrix @ train_matrix.T

    result = {}
    for i, qid in enumerate(target["query_id"]):
        row = sims.getrow(i)
        if row.nnz == 0:
            result[qid] = []
            continue
        pairs = sorted(zip(row.indices, row.data), key=lambda item: item[1], reverse=True)
        result[qid] = pairs[:top_n]
    return result


def build_candidates(
    queries: pd.DataFrame,
    train: pd.DataFrame,
    laws: pd.DataFrame,
    courts: pd.DataFrame,
    semantic: pd.DataFrame | None,
    knn_top: int,
    cooc_top: int,
    family_top: int,
    code_top: int,
    broad_law: bool,
    broad_court: bool,
    broad_court_limit: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    valid, by_article, by_code, bge_base, court_prefix, bge_roman = build_valid_indexes(laws, courts)
    co = build_gold_cooccurrence(train)
    knn = fit_query_knn(train, queries, knn_top)

    semantic_map = defaultdict(list)
    if semantic is not None:
        sem = semantic.copy()
        sem["citation"] = sem["citation"].map(canonicalize_citation)
        sem = sem[sem["citation"].map(is_complete_citation)]
        for row in sem.itertuples(index=False):
            semantic_map[row.query_id].append((row.citation, float(row.confidence)))

    global_gold = Counter()
    code_gold = defaultdict(Counter)
    for citations in train["gold_citations"].map(parse_citations):
        for citation in citations:
            global_gold[citation] += 1
            code = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", citation)
            if code:
                code_gold[code.group(1)][citation] += 1

    for qrow in queries.itertuples(index=False):
        qid = qrow.query_id
        query = normalize_spaces(qrow.query)
        explicit = extract_explicit(query)

        for rank, citation in enumerate(explicit, 1):
            add_candidate(rows, qid, citation, "explicit", 100.0, rank)

            key = article_key(citation)
            if key:
                for r, related in enumerate(by_article.get(key, [])[:family_top], 1):
                    add_candidate(rows, qid, related, "article_family", 50.0 / r, r)
                for r, (related, count) in enumerate(co.get(key, Counter()).most_common(cooc_top), 1):
                    add_candidate(rows, qid, related, "cooc_from_article", float(count), r)

            bge_match = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", citation)
            if bge_match:
                for r, related in enumerate(bge_base.get(bge_match.group(1), [])[:family_top], 1):
                    add_candidate(rows, qid, related, "bge_family", 50.0 / r, r)

            for r, (related, count) in enumerate(co.get(citation, Counter()).most_common(cooc_top), 1):
                add_candidate(rows, qid, related, "cooc_from_exact", float(count), r)

        for r, (citation, conf) in enumerate(semantic_map.get(qid, []), 1):
            add_candidate(rows, qid, citation, "semantic", conf, r)

        for r, (train_idx, sim) in enumerate(knn.get(qid, []), 1):
            for j, citation in enumerate(parse_citations(train.iloc[train_idx]["gold_citations"]), 1):
                add_candidate(rows, qid, citation, "train_knn_gold", float(sim), r * 1000 + j)

        codes = query_codes(query)
        for code in codes:
            if code in by_code:
                for r, citation in enumerate(by_code[code][:code_top], 1):
                    add_candidate(rows, qid, citation, "code_family", 1.0 / r, r)
            for r, (citation, count) in enumerate(code_gold.get(code, Counter()).most_common(code_top), 1):
                add_candidate(rows, qid, citation, "code_gold_prior", float(count), r)

        for r, (citation, count) in enumerate(global_gold.most_common(50), 1):
            if citation.startswith("Art. 100 Abs. 1 BGG") or citation.startswith("Art. 29 Abs. 2 BV"):
                add_candidate(rows, qid, citation, "procedural_prior", float(count), r)

        broad_codes, broad_prefixes, broad_romans = infer_broad_targets(query)
        if broad_law:
            for code in sorted(broad_codes):
                for r, citation in enumerate(by_code.get(code, []), 1):
                    add_candidate(rows, qid, citation, "broad_code_all", 0.1, r)

        if broad_court:
            for prefix in sorted(broad_prefixes):
                for r, citation in enumerate(court_prefix.get(prefix, [])[:broad_court_limit], 1):
                    add_candidate(rows, qid, citation, "broad_court_prefix", 0.01, r)
            for roman in sorted(broad_romans):
                for r, citation in enumerate(bge_roman.get(roman, [])[:broad_court_limit], 1):
                    add_candidate(rows, qid, citation, "broad_bge_roman", 0.01, r)

    cand = pd.DataFrame(rows).drop_duplicates(["query_id", "citation", "source"], keep="first")
    cand = cand[cand["citation"].isin(valid) | cand["source"].isin(["semantic", "train_knn_gold"])]
    return cand


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--semantic", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--knn-top", type=int, default=50)
    parser.add_argument("--cooc-top", type=int, default=80)
    parser.add_argument("--family-top", type=int, default=80)
    parser.add_argument("--code-top", type=int, default=200)
    parser.add_argument("--broad-law", action="store_true")
    parser.add_argument("--broad-court", action="store_true")
    parser.add_argument("--broad-court-limit", type=int, default=400000)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    train = pd.read_csv(args.train)
    laws = pd.read_csv(args.laws)
    courts = pd.read_csv(args.courts, usecols=["citation"])
    semantic = pd.read_csv(args.semantic) if args.semantic else None

    cand = build_candidates(
        queries=queries,
        train=train,
        laws=laws,
        courts=courts,
        semantic=semantic,
        knn_top=args.knn_top,
        cooc_top=args.cooc_top,
        family_top=args.family_top,
        code_top=args.code_top,
        broad_law=args.broad_law,
        broad_court=args.broad_court,
        broad_court_limit=args.broad_court_limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(f"rows={len(cand)} queries={cand['query_id'].nunique()} mean_candidates={cand.groupby('query_id')['citation'].nunique().mean():.2f}")
    print(cand["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
