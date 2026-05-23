import argparse
from pathlib import Path

import pandas as pd


def parse_citations(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def citation_scores(predicted: list[str], gold: list[str]) -> tuple[float, float, float, int, int, int]:
    pred_set = set(predicted)
    gold_set = set(gold)
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp, fp, fn


def evaluate(submission: pd.DataFrame, gold: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    merged = gold[["query_id", "gold_citations"]].merge(
        submission[["query_id", "predicted_citations"]],
        on="query_id",
        how="left",
    )
    merged["predicted_citations"] = merged["predicted_citations"].fillna("")

    rows = []
    for row in merged.itertuples(index=False):
        pred = parse_citations(row.predicted_citations)
        target = parse_citations(row.gold_citations)
        precision, recall, f1, tp, fp, fn = citation_scores(pred, target)
        rows.append(
            {
                "query_id": row.query_id,
                "n_pred": len(set(pred)),
                "n_gold": len(set(target)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "false_positive": ";".join(sorted(set(pred) - set(target))),
                "false_negative": ";".join(sorted(set(target) - set(pred))),
            }
        )

    result = pd.DataFrame(rows)
    print(f"queries={len(result)}")
    print(f"macro_f1={result['f1'].mean():.6f}")
    print(f"macro_precision={result['precision'].mean():.6f}")
    print(f"macro_recall={result['recall'].mean():.6f}")
    print(f"pred_count_mean={result['n_pred'].mean():.3f}")
    print(f"gold_count_mean={result['n_gold'].mean():.3f}")

    if verbose:
        print(result[["query_id", "n_pred", "n_gold", "tp", "fp", "fn", "precision", "recall", "f1"]].to_string(index=False))

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--details", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    submission = pd.read_csv(args.submission)
    gold = pd.read_csv(args.gold)
    result = evaluate(submission, gold, verbose=args.verbose)
    if args.details:
        args.details.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.details, index=False)
        print(f"wrote_details={args.details}")


if __name__ == "__main__":
    main()
