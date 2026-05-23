import argparse
from pathlib import Path

import pandas as pd

from lexical_laws import canonicalize_citation, parse_citations


def evaluate(candidates: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    candidates = candidates.copy()
    candidates["citation"] = candidates["citation"].map(canonicalize_citation)
    source_sets = {
        source: candidates[candidates["source"] == source].groupby("query_id")["citation"].apply(set).to_dict()
        for source in sorted(candidates["source"].unique())
    }
    all_sets = candidates.groupby("query_id")["citation"].apply(set).to_dict()

    rows = []
    missing_rows = []
    for row in gold.itertuples(index=False):
        gold_cits = set(parse_citations(row.gold_citations))
        cand_set = all_sets.get(row.query_id, set())
        hit = gold_cits & cand_set
        missing = gold_cits - cand_set
        item = {
            "query_id": row.query_id,
            "n_gold": len(gold_cits),
            "n_candidates": len(cand_set),
            "n_hit": len(hit),
            "n_missing": len(missing),
            "recall": len(hit) / len(gold_cits) if gold_cits else 1.0,
        }
        for source, by_query in source_sets.items():
            s_hit = gold_cits & by_query.get(row.query_id, set())
            item[f"hit_{source}"] = len(s_hit)
        rows.append(item)
        for citation in sorted(missing):
            missing_rows.append({"query_id": row.query_id, "missing_citation": citation})

    result = pd.DataFrame(rows)
    print(f"queries={len(result)}")
    print(f"mean_recall={result['recall'].mean():.6f}")
    print(f"min_recall={result['recall'].min():.6f}")
    print(f"full_recall_queries={(result['recall'] == 1.0).sum()}/{len(result)}")
    print(f"mean_candidates={result['n_candidates'].mean():.2f}")
    print(f"p95_candidates={result['n_candidates'].quantile(0.95):.2f}")
    print("\nWorst queries:")
    print(result.sort_values(["recall", "n_missing"]).head(20).to_string(index=False))
    return result, pd.DataFrame(missing_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--missing", type=Path)
    args = parser.parse_args()

    candidates = pd.read_csv(args.candidates)
    gold = pd.read_csv(args.gold)
    summary, missing = evaluate(candidates, gold)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.summary, index=False)
        print(f"wrote_summary={args.summary}")
    if args.missing:
        args.missing.parent.mkdir(parents=True, exist_ok=True)
        missing.to_csv(args.missing, index=False)
        print(f"wrote_missing={args.missing}")


if __name__ == "__main__":
    main()
