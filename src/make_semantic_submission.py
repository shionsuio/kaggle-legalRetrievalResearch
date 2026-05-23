import argparse
from pathlib import Path

import pandas as pd


def make_submission(candidates_path: Path, test_path: Path, output_path: Path, top_k: int) -> None:
    candidates = pd.read_csv(candidates_path)
    test = pd.read_csv(test_path)

    required = {"query_id", "citation", "confidence"}
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"Missing columns in candidates: {sorted(missing)}")

    candidates = candidates.copy()
    candidates["_order"] = range(len(candidates))
    candidates = candidates.drop_duplicates(["query_id", "citation"], keep="first")
    candidates = candidates.sort_values(
        ["query_id", "confidence", "_order"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    predictions = (
        candidates.groupby("query_id", sort=False)
        .head(top_k)
        .groupby("query_id")["citation"]
        .apply(lambda values: ";".join(values))
    )

    submission = test[["query_id"]].copy()
    submission["predicted_citations"] = submission["query_id"].map(predictions).fillna("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    counts = submission["predicted_citations"].map(lambda value: 0 if not value else value.count(";") + 1)
    print(f"Wrote {output_path}")
    print(f"Rows: {len(submission)}")
    print(f"Prediction count: min={counts.min()} mean={counts.mean():.2f} max={counts.max()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, default=Path("external/legal-ir-semantic-citations-v1/semantic_citations.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    args = parser.parse_args()
    make_submission(args.candidates, args.test, args.output, args.top_k)


if __name__ == "__main__":
    main()
