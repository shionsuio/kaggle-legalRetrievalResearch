import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class CategoryRule:
    name: str
    strong: tuple[str, ...]
    medium: tuple[str, ...]
    codes: tuple[str, ...]
    bge_series: tuple[str, ...]
    docket_prefixes: tuple[str, ...]
    keywords_de: tuple[str, ...]


CATEGORY_RULES = [
    CategoryRule(
        name="pretrial_detention",
        strong=("pre-trial detention", "detention", "collusion", "art. 221", "stpo", "risk of collusion"),
        medium=("accused", "proportionality", "extension", "remand", "flight risk", "custody"),
        codes=("StPO", "StGB", "BGG", "StBOG", "BV"),
        bge_series=("I", "IV"),
        docket_prefixes=("1B_", "7B_"),
        keywords_de=("Untersuchungshaft", "Kollusionsgefahr", "Verhaeltnismaessigkeit", "Fluchtgefahr"),
    ),
    CategoryRule(
        name="disability_insurance",
        strong=("disability", "invalidity", "ivg", "atsg", "work capacity", "vocational"),
        medium=("insurance", "job-seeking", "warehouse", "earning capacity", "medical", "employment"),
        codes=("ATSG", "IVG", "BGG"),
        bge_series=("V",),
        docket_prefixes=("8C_", "9C_"),
        keywords_de=("Invaliditaet", "Arbeitsunfaehigkeit", "Erwerbsunfaehigkeit", "Invalidenversicherung"),
    ),
    CategoryRule(
        name="inheritance_will",
        strong=("will", "estate", "heir", "inheritance", "testament", "predecease"),
        medium=("handwritten", "bequest", "legacy", "executed", "partner", "died"),
        codes=("ZGB", "OR", "BGG"),
        bge_series=("III",),
        docket_prefixes=("5A_",),
        keywords_de=("Testament", "Erbschaft", "Erbrecht", "letztwillige Verfuegung", "Erblasser"),
    ),
    CategoryRule(
        name="child_custody_support",
        strong=("custody", "visitation", "child support", "children", "parent", "co-parent"),
        medium=("maintenance", "divorced", "contact", "care", "minor", "prison sentence"),
        codes=("ZGB", "BGG"),
        bge_series=("III",),
        docket_prefixes=("5A_",),
        keywords_de=("Obhut", "Sorgerecht", "Besuchsrecht", "Kindesunterhalt", "Scheidung"),
    ),
    CategoryRule(
        name="contract_tort_damages",
        strong=("damages", "contract", "liable", "liability", "standard of care", "gross negligence"),
        medium=("installer", "reservoir", "fire", "gratuitous", "assistance", "work and services", "mandate"),
        codes=("OR", "ZGB", "BGG"),
        bge_series=("III", "IV"),
        docket_prefixes=("4A_",),
        keywords_de=("Schadenersatz", "Werkvertrag", "Auftrag", "Sorgfaltspflicht", "Fahrlaessigkeit"),
    ),
    CategoryRule(
        name="property_possession_donation",
        strong=("property", "possession", "donated", "donation", "title", "owner"),
        medium=("timepiece", "chronometer", "partner", "visually impaired", "validly", "gift"),
        codes=("ZGB", "OR", "IPRG", "BGG", "StGB"),
        bge_series=("III",),
        docket_prefixes=("5A_", "4A_"),
        keywords_de=("Besitz", "Eigentum", "Schenkung", "Fahrnis", "Eigentumsklage"),
    ),
    CategoryRule(
        name="criminal_public_office",
        strong=("disloyal management", "public interests", "town council", "municipal", "public funds"),
        medium=("criminal", "community trust", "grants", "board", "publicly funded", "conflict", "indictment", "remand", "prior remand directive"),
        codes=("StGB", "StPO", "BGG", "BV"),
        bge_series=("IV", "III"),
        docket_prefixes=("6B_",),
        keywords_de=(
            "ungetreue Amtsfuehrung",
            "ungetreue Geschaeftsbesorgung",
            "oeffentliche Interessen",
            "Anklageschrift",
            "Rueckweisung",
            "Rueckweisungsentscheid",
            "arrêt de renvoi",
            "autorité de l'arrêt de renvoi",
            "acte d'accusation",
        ),
    ),
    CategoryRule(
        name="banking_mandate_currency",
        strong=("bank", "account", "portfolio", "mandate", "forged", "signature", "currency"),
        medium=("statement-hold", "30 days", "euro", "swiss francs", "transfer", "power of attorney", "exculpatory"),
        codes=("OR", "ZPO", "ZGB", "SchKG", "BGG"),
        bge_series=("III",),
        docket_prefixes=("4A_",),
        keywords_de=("Bank", "Konto", "Auftrag", "Vollmacht", "Unterschrift", "Waerung"),
    ),
    CategoryRule(
        name="foreign_person_status",
        strong=("national", "foreign", "peruvian", "belize", "neighbouring state"),
        medium=("born", "returned", "forum state", "resident", "state"),
        codes=("ZGB", "IPRG", "BGG"),
        bge_series=("II", "III"),
        docket_prefixes=("2C_",),
        keywords_de=("Auslaender", "Staatsangehoerigkeit", "Wohnsitz", "Aufenthalt", "IPRG"),
    ),
]


def score_category(query: str, rule: CategoryRule) -> tuple[int, list[str]]:
    text = query.lower()
    hits: list[str] = []
    score = 0
    for term in rule.strong:
        if term in text:
            score += 3
            hits.append(term)
    for term in rule.medium:
        if term in text:
            score += 1
            hits.append(term)
    for code in rule.codes:
        pattern = rf"(?<![A-Za-z0-9]){re.escape(code.lower())}(?![A-Za-z0-9])"
        if re.search(pattern, text):
            score += 4
            hits.append(code)
    return score, hits


def classify_query(query: str, max_categories: int, min_categories: int, threshold_ratio: float) -> list[dict]:
    scored = []
    for rule in CATEGORY_RULES:
        score, hits = score_category(query, rule)
        scored.append((rule, score, hits))
    scored.sort(key=lambda item: (item[1], item[0].name), reverse=True)
    max_score = scored[0][1] if scored else 0

    selected = []
    for rule, score, hits in scored:
        if score <= 0:
            continue
        if len(selected) < min_categories or score >= max_score * threshold_ratio:
            selected.append({"rule": rule, "score": score, "hits": hits})
        if len(selected) >= max_categories:
            break

    if not selected:
        for rule, score, hits in scored[:min_categories]:
            selected.append({"rule": rule, "score": score, "hits": hits})
    return selected


def classify_dataframe(queries: pd.DataFrame, max_categories: int, min_categories: int, threshold_ratio: float) -> pd.DataFrame:
    rows = []
    for row in queries.itertuples(index=False):
        selected = classify_query(row.query, max_categories, min_categories, threshold_ratio)
        for rank, item in enumerate(selected, 1):
            rule = item["rule"]
            rows.append(
                {
                    "query_id": row.query_id,
                    "category_rank": rank,
                    "category": rule.name,
                    "category_score": item["score"],
                    "hits": "|".join(item["hits"]),
                    "codes": "|".join(rule.codes),
                    "bge_series": "|".join(rule.bge_series),
                    "docket_prefixes": "|".join(rule.docket_prefixes),
                    "keywords_de": "|".join(rule.keywords_de),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-categories", type=int, default=3)
    parser.add_argument("--min-categories", type=int, default=1)
    parser.add_argument("--threshold-ratio", type=float, default=0.5)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    out = classify_dataframe(queries, args.max_categories, args.min_categories, args.threshold_ratio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(out[["query_id", "category_rank", "category", "category_score", "hits"]].to_string(index=False))


if __name__ == "__main__":
    main()
