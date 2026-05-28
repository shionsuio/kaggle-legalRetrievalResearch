import argparse
import json
import re
from pathlib import Path

import pandas as pd


def court_base(citation: str) -> str:
    bge = re.match(r"(BGE\s+\d+\s+[IVX]+\s+\d+)", str(citation))
    if bge:
        return bge.group(1)
    docket = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", str(citation))
    if docket:
        return docket.group(1)
    return str(citation)


def load_selected(path: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        out[row["query_id"]] = set(map(str, row.get("selected_bases", [])))
    return out


DEFAULT_K_BY_CATEGORY = {
    "pretrial_detention": 5,
    "disability_insurance": 44,
    "inheritance_will": 14,
    "child_custody_support": 16,
    "contract_tort_damages": 3,
    "property_possession_donation": 14,
    "criminal_public_office": 51,
    "banking_mandate_currency": 20,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--categories", type=Path, default=Path("reports/val_legal_categories_v4.csv"))
    parser.add_argument("--selector-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--article-k", type=int, default=3)
    parser.add_argument("--court-k", type=int, default=2)
    args = parser.parse_args()

    scores = pd.read_csv(args.scores, low_memory=False)
    categories = pd.read_csv(args.categories)
    selected = load_selected(args.selector_output)
    top1 = categories[categories["category_rank"].eq(1)][["query_id", "category"]].drop_duplicates("query_id")
    cat_map = dict(zip(top1["query_id"], top1["category"]))

    rows = []
    for query_id, group in scores.groupby("query_id", sort=False):
        ordered = group.sort_values(["score", "min_rank", "citation"], ascending=[False, True, True]).copy()
        category = cat_map.get(query_id, "")
        default_k = DEFAULT_K_BY_CATEGORY.get(category, 13)
        if query_id not in selected:
            rows.append({"query_id": query_id, "predicted_citations": ";".join(ordered.head(default_k)["citation"].tolist())})
            continue

        ordered["base"] = ordered["citation"].map(court_base)
        articles = ordered[ordered["type"].eq("article")].head(args.article_k)
        courts = ordered[ordered["type"].isin(["bge", "docket"]) & ordered["base"].isin(selected[query_id])]
        court_pick = courts.drop_duplicates("base").head(args.court_k)
        merged = pd.concat([articles, court_pick], ignore_index=True)
        merged = merged.sort_values(["score", "min_rank", "citation"], ascending=[False, True, True]).head(args.article_k + args.court_k)
        rows.append({"query_id": query_id, "predicted_citations": ";".join(merged["citation"].tolist())})

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
