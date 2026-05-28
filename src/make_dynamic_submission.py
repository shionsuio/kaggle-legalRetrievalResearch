import argparse
from pathlib import Path

import pandas as pd


DEFAULT_K_BY_CATEGORY = {
    "pretrial_detention": 6,
    "disability_insurance": 44,
    "inheritance_will": 10,
    "child_custody_support": 10,
    "contract_tort_damages": 5,
    "property_possession_donation": 10,
    "criminal_public_office": 51,
}


def parse_overrides(values: list[str]) -> dict[str, int]:
    out = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected CATEGORY=N, got {value!r}")
        key, raw = value.split("=", 1)
        out[key] = int(raw)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--categories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--default-k", type=int, default=13)
    parser.add_argument("--category-k", action="append", default=[], help="Override category-specific K, e.g. disability_insurance=44")
    args = parser.parse_args()

    scores = pd.read_csv(args.scores, low_memory=False)
    categories = pd.read_csv(args.categories)
    top1 = categories[categories["category_rank"].eq(1)][["query_id", "category"]].drop_duplicates("query_id")
    cat_map = dict(zip(top1["query_id"], top1["category"]))

    k_by_category = dict(DEFAULT_K_BY_CATEGORY)
    k_by_category.update(parse_overrides(args.category_k))

    rows = []
    for query_id, group in scores.groupby("query_id", sort=False):
        category = cat_map.get(query_id, "")
        k = k_by_category.get(category, args.default_k)
        ordered = group.sort_values(["score", "min_rank", "citation"], ascending=[False, True, True])
        rows.append(
            {
                "query_id": query_id,
                "predicted_citations": ";".join(ordered.head(k)["citation"].tolist()),
                "category": category,
                "k": k,
            }
        )

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(out[["query_id", "category", "k"]].to_string(index=False))


if __name__ == "__main__":
    main()
