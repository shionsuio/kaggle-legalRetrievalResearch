import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from extract_query_features import build_feature_rows, split_pipe
from rank_allowed_knn import build_knn_prior
from rank_stage1_allowed import filter_allowed
from rank_stage1_candidates import build_scores, court_base


def citation_type(citation: str) -> str:
    if str(citation).startswith("Art."):
        return "article"
    if str(citation).startswith("BGE"):
        return "bge"
    if re.match(r"^[1-9][A-Z]_", str(citation)):
        return "docket"
    return "other"


def article_number(citation: str) -> str:
    match = re.match(r"Art\.?\s*(\d+[a-zA-Z]*)", str(citation))
    return match.group(1) if match else ""


def article_code(citation: str) -> str:
    match = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", str(citation))
    return match.group(1) if match else ""


def topn_scores(arr: np.ndarray, doc_ids: list[str], top_n: int) -> dict[str, float]:
    if arr.size == 0:
        return {}
    n = min(top_n, arr.size)
    idx = np.argpartition(arr, -n)[-n:]
    idx = idx[np.argsort(arr[idx])[::-1]]
    return {doc_ids[i]: float(arr[i]) for i in idx if arr[i] > 0}


def build_law_similarity(
    features: pd.DataFrame,
    allowed: pd.DataFrame,
    laws: pd.DataFrame,
    top_n: int,
) -> dict[str, dict[str, float]]:
    if top_n <= 0:
        return {}
    article_citations = set(allowed.loc[allowed["citation"].map(citation_type).eq("article"), "citation"])
    laws = laws[laws["citation"].isin(article_citations)].fillna("").copy()
    if laws.empty:
        return {}

    laws["doc_text"] = (
        laws["citation"].astype(str)
        + " "
        + laws.get("title", "").astype(str)
        + " "
        + laws["text"].astype(str).str.slice(0, 2500)
    )

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_df=0.5,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    doc_matrix = vectorizer.fit_transform(laws["doc_text"])
    doc_ids = laws["citation"].tolist()

    sims: dict[str, dict[str, float]] = {}
    for row in features.itertuples(index=False):
        qvec = vectorizer.transform([row.search_text])
        arr = (doc_matrix @ qvec.T).toarray().ravel()
        sims[row.query_id] = topn_scores(arr, doc_ids, top_n)
    return sims


def build_court_similarity(
    features: pd.DataFrame,
    allowed: pd.DataFrame,
    courts: pd.DataFrame,
    top_n: int,
) -> dict[str, dict[str, float]]:
    if top_n <= 0:
        return {}
    bases = set(allowed.loc[allowed["citation"].map(citation_type).isin(["bge", "docket"]), "citation"].map(court_base))
    if not bases:
        return {}

    court_docs = courts.fillna("").copy()
    court_docs["base"] = court_docs["citation"].map(court_base)
    court_docs = court_docs[court_docs["base"].isin(bases)]
    if court_docs.empty:
        return {}

    agg = (
        court_docs.groupby("base", sort=False)["text"]
        .apply(lambda values: " ".join(str(v)[:600] for v in values.head(8)))
        .reset_index()
    )
    agg["doc_text"] = agg["base"].astype(str) + " " + agg["text"].astype(str)

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=1,
        max_df=0.7,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    doc_matrix = vectorizer.fit_transform(agg["doc_text"])
    doc_ids = agg["base"].tolist()

    sims: dict[str, dict[str, float]] = {}
    for row in features.itertuples(index=False):
        qvec = vectorizer.transform([row.search_text])
        arr = (doc_matrix @ qvec.T).toarray().ravel()
        sims[row.query_id] = topn_scores(arr, doc_ids, top_n)
    return sims


def rerank(
    allowed: pd.DataFrame,
    features: pd.DataFrame,
    law_sim: dict[str, dict[str, float]],
    court_sim: dict[str, dict[str, float]],
    article_lambda: float,
    court_lambda: float,
    explicit_article_bonus: float,
    explicit_code_bonus: float,
    generic_article_penalty: float,
) -> pd.DataFrame:
    feature_map = {row.query_id: row for row in features.itertuples(index=False)}
    out = allowed.copy()
    out["type"] = out["citation"].map(citation_type)
    out["base"] = out["citation"].map(court_base)
    out["article_no"] = out["citation"].map(article_number)
    out["article_code"] = out["citation"].map(article_code)

    article_bonus = []
    code_bonus = []
    generic_penalty = []
    law_bonus = []
    court_bonus = []

    familyish = {"inheritance_will", "child_custody_support", "property_possession_donation"}
    custody_contact_terms = {"visitation", "contact", "overnight", "weekends"}
    custody_support_terms = {"child support", "maintenance", "custodial", "non-custodial", "prison", "overseas", "sale", "enforcement"}
    disability_article_terms = {"medical", "employment", "work capacity", "earning capacity", "vocational", "invalidity", "insurance"}
    criminal_issue_terms = {"disloyal management", "public interests", "indictment", "remand", "publicly funded", "municipal", "town council"}
    banking_issue_terms = {"bank", "account", "portfolio", "mandate", "forged", "signature", "currency", "transfer", "swiss francs", "euro", "power of attorney"}
    inheritance_issue_terms = {"will", "estate", "testament", "predecease", "handwritten", "heir", "legacy", "bequest"}
    possession_issue_terms = {"property", "possession", "donation", "donated", "title", "owner", "gift", "chronometer", "timepiece", "heirship"}

    for row in out.itertuples(index=False):
        feat = feature_map.get(row.query_id)
        explicit_articles = set(split_pipe(feat.explicit_articles)) if feat else set()
        explicit_codes = set(split_pipe(feat.explicit_codes)) if feat else set()
        allowed_codes = set(split_pipe(feat.allowed_codes)) if feat else set()
        primary = feat.primary_category if feat else ""
        issue_blob = ""
        if feat:
            issue_blob = " ".join([str(feat.issue_terms), str(feat.procedure_terms)]).lower()

        art_bonus = 0.0
        c_bonus = 0.0
        penalty = 0.0
        if row.type == "article":
            if row.citation in explicit_articles:
                art_bonus += explicit_article_bonus
            elif any(
                row.article_no and row.article_code and token.startswith(f"Art. {row.article_no}") and token.endswith(row.article_code)
                for token in explicit_articles
            ):
                art_bonus += explicit_article_bonus * 0.55
            if row.article_code and row.article_code in explicit_codes:
                c_bonus += explicit_code_bonus
            elif row.article_code and row.article_code in allowed_codes:
                c_bonus += explicit_code_bonus * 0.35
            if primary in familyish and row.train_article_prior > 0 and row.article_code == "ZGB" and row.article_code not in explicit_codes:
                penalty = generic_article_penalty * math.log1p(float(row.train_article_prior))
            if primary == "child_custody_support":
                if row.article_code == "ZGB" and row.article_no in {"133", "273", "274"} and any(term in issue_blob for term in custody_contact_terms):
                    art_bonus += 38.0
                if row.article_code == "ZGB" and row.article_no in {"129", "277", "285", "286", "288", "291", "292", "308"} and any(term in issue_blob for term in custody_support_terms):
                    art_bonus += 38.0
                if row.article_code == "BGG" and row.article_no == "100" and any(term in issue_blob for term in custody_support_terms):
                    art_bonus += 18.0
            if primary == "disability_insurance" and any(term in issue_blob for term in disability_article_terms):
                if row.article_code == "ATSG" and row.article_no in {"6", "8", "16", "21", "56", "60", "61"}:
                    art_bonus += 28.0
                if row.article_code == "IVG" and row.article_no in {"1", "4", "8", "17", "18d", "28", "29", "69"}:
                    art_bonus += 28.0
                if row.article_code == "BGG" and row.article_no in {"82", "100", "113"}:
                    art_bonus += 12.0
            if primary == "criminal_public_office" and any(term in issue_blob for term in criminal_issue_terms):
                if row.article_code == "StGB" and row.article_no in {"12", "25", "26", "42", "44", "49", "50", "110", "314", "333"}:
                    art_bonus += 26.0
                if row.article_code == "StPO" and row.article_no in {"9", "333", "428", "429", "436"}:
                    art_bonus += 24.0
                if row.article_code == "BGG" and row.article_no in {"100", "107"}:
                    art_bonus += 12.0
                if row.article_code == "BV" and row.article_no in {"29", "32"}:
                    art_bonus += 12.0
            if primary == "banking_mandate_currency" and any(term in issue_blob for term in banking_issue_terms):
                if row.article_code == "OR" and row.article_no in {"84", "100", "101", "397"}:
                    art_bonus += 30.0
                if row.article_code == "ZPO" and row.article_no in {"176", "181", "300", "405"}:
                    art_bonus += 30.0
                if row.article_code == "ZGB" and row.article_no in {"2", "4"}:
                    art_bonus += 18.0
                if row.article_code == "SchKG" and row.article_no in {"67"}:
                    art_bonus += 18.0
                if row.article_code == "BGG" and row.article_no in {"100"}:
                    art_bonus += 10.0
            if primary == "inheritance_will" and any(term in issue_blob for term in inheritance_issue_terms):
                if row.article_code == "ZGB" and row.article_no in {"458", "467", "469", "471", "505", "520a"}:
                    art_bonus += 34.0
                if row.article_code == "OR" and row.article_no in {"20"}:
                    art_bonus += 22.0
                if row.article_code == "BGG" and row.article_no in {"100"}:
                    art_bonus += 10.0
            if primary == "property_possession_donation" and any(term in issue_blob for term in possession_issue_terms):
                if row.article_code == "ZGB" and row.article_no in {"3", "8", "16", "197", "641", "933", "934", "940"}:
                    art_bonus += 26.0
                if row.article_code == "IPRG" and row.article_no in {"98", "100"}:
                    art_bonus += 20.0
                if row.article_code == "OR" and row.article_no in {"15", "245"}:
                    art_bonus += 16.0
                if row.article_code == "StGB" and row.article_no in {"292"}:
                    art_bonus += 12.0

        article_bonus.append(art_bonus)
        code_bonus.append(c_bonus)
        generic_penalty.append(penalty)
        law_bonus.append(article_lambda * law_sim.get(row.query_id, {}).get(row.citation, 0.0) if row.type == "article" else 0.0)
        extra_court = 0.0
        if feat:
            if primary == "disability_insurance" and any(term in issue_blob for term in disability_article_terms):
                if row.type == "bge" and " V " in str(row.base):
                    extra_court += 8.0
                if row.type == "docket" and str(row.citation).startswith(("8C_", "9C_")):
                    extra_court += 8.0
            if primary == "criminal_public_office" and any(term in issue_blob for term in criminal_issue_terms):
                if row.type == "bge" and " IV " in str(row.base):
                    extra_court += 6.0
                if row.type == "docket" and str(row.citation).startswith("6B_"):
                    extra_court += 6.0
            if primary == "banking_mandate_currency" and any(term in issue_blob for term in banking_issue_terms):
                if row.type == "bge" and " III " in str(row.base):
                    extra_court += 5.0
                if row.type == "docket" and str(row.citation).startswith("4A_"):
                    extra_court += 5.0
            if primary == "inheritance_will" and any(term in issue_blob for term in inheritance_issue_terms):
                if row.type == "bge" and " III " in str(row.base):
                    extra_court += 6.0
            if primary == "property_possession_donation" and any(term in issue_blob for term in possession_issue_terms):
                if row.type == "bge" and " III " in str(row.base):
                    extra_court += 6.0
        court_bonus.append((court_lambda * court_sim.get(row.query_id, {}).get(row.base, 0.0) if row.type in {"bge", "docket"} else 0.0) + extra_court)

    out["query_article_bonus"] = article_bonus
    out["query_code_bonus"] = code_bonus
    out["generic_article_penalty"] = generic_penalty
    out["law_sim_bonus"] = law_bonus
    out["court_sim_bonus"] = court_bonus
    out["score"] = (
        out["score"]
        + out["query_article_bonus"]
        + out["query_code_bonus"]
        + out["law_sim_bonus"]
        + out["court_sim_bonus"]
        - out["generic_article_penalty"]
    )
    return out


def make_submission(scores: pd.DataFrame, categories: pd.DataFrame, default_k: int) -> pd.DataFrame:
    k_by_category = {
        "pretrial_detention": 5,
        "disability_insurance": 44,
        "inheritance_will": 14,
        "child_custody_support": 16,
        "contract_tort_damages": 3,
        "property_possession_donation": 14,
        "criminal_public_office": 51,
        "banking_mandate_currency": 20,
    }
    top1 = categories[categories["category_rank"].eq(1)][["query_id", "category"]].drop_duplicates("query_id")
    cat_map = dict(zip(top1["query_id"], top1["category"]))

    rows = []
    for query_id, group in scores.groupby("query_id", sort=False):
        category = cat_map.get(query_id, "")
        k = k_by_category.get(category, default_k)
        ordered = group.sort_values(["score", "min_rank", "citation"], ascending=[False, True, True])
        rows.append(
            {
                "query_id": query_id,
                "predicted_citations": ";".join(ordered.head(k)["citation"].tolist()),
                "category": category,
                "k": k,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--laws", type=Path, default=Path("data/laws_de.csv"))
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--submission-output", type=Path, required=True)
    parser.add_argument("--scores-output", type=Path)
    parser.add_argument("--features-output", type=Path)
    parser.add_argument("--default-k", type=int, default=13)
    parser.add_argument("--knn-top-n", type=int, default=20)
    parser.add_argument("--knn-lambda", type=float, default=80.0)
    parser.add_argument("--disable-category", action="append", default=["disability_insurance"])
    parser.add_argument("--article-lambda", type=float, default=120.0)
    parser.add_argument("--court-lambda", type=float, default=75.0)
    parser.add_argument("--law-top-n", type=int, default=400)
    parser.add_argument("--court-top-n", type=int, default=600)
    parser.add_argument("--explicit-article-bonus", type=float, default=45.0)
    parser.add_argument("--explicit-code-bonus", type=float, default=20.0)
    parser.add_argument("--generic-article-penalty", type=float, default=6.0)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    train = pd.read_csv(args.train)
    queries = pd.read_csv(args.queries)
    categories = pd.read_csv(args.categories)
    laws = pd.read_csv(args.laws)
    courts = pd.read_csv(args.courts)

    base_scores = build_scores(candidates, train, bm25=None)
    allowed = filter_allowed(base_scores, categories)
    knn_prior = build_knn_prior(train, queries, args.knn_top_n)
    allowed = allowed.copy()
    allowed["knn_prior"] = [
        knn_prior.get(qid, {}).get(citation, 0.0)
        for qid, citation in zip(allowed["query_id"], allowed["citation"])
    ]
    allowed["score"] = allowed["score"] + args.knn_lambda * allowed["knn_prior"]

    if args.disable_category:
        top1 = categories[categories["category_rank"].eq(1)][["query_id", "category"]].drop_duplicates("query_id")
        disabled_by_qid = dict(zip(top1["query_id"], top1["category"]))
        mask = allowed["query_id"].map(lambda qid: disabled_by_qid.get(qid, "") in set(args.disable_category))
        allowed.loc[mask, "score"] = allowed.loc[mask, "score"] - args.knn_lambda * allowed.loc[mask, "knn_prior"]
        allowed.loc[mask, "knn_prior"] = 0.0

    features = build_feature_rows(queries, categories)
    law_sim = build_law_similarity(features, allowed, laws, args.law_top_n)
    court_sim = build_court_similarity(features, allowed, courts, args.court_top_n)
    reranked = rerank(
        allowed=allowed,
        features=features,
        law_sim=law_sim,
        court_sim=court_sim,
        article_lambda=args.article_lambda,
        court_lambda=args.court_lambda,
        explicit_article_bonus=args.explicit_article_bonus,
        explicit_code_bonus=args.explicit_code_bonus,
        generic_article_penalty=args.generic_article_penalty,
    )
    submission = make_submission(reranked, categories, args.default_k)

    args.submission_output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_output, index=False)
    print(f"wrote_submission={args.submission_output}")
    if args.scores_output:
        args.scores_output.parent.mkdir(parents=True, exist_ok=True)
        reranked.to_csv(args.scores_output, index=False)
        print(f"wrote_scores={args.scores_output}")
    if args.features_output:
        args.features_output.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(args.features_output, index=False)
        print(f"wrote_features={args.features_output}")


if __name__ == "__main__":
    main()
