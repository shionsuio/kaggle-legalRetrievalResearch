import argparse
import re
from pathlib import Path

import pandas as pd


def docket_base(citation: str, prefix: str) -> str | None:
    match = re.match(rf"({re.escape(prefix)}[0-9]+/[0-9]{{4}})", str(citation))
    return match.group(1) if match else None


def augment_candidates(
    base_candidates: pd.DataFrame,
    full_candidates: pd.DataFrame,
    bm25_bases: pd.DataFrame,
    prefix: str,
    top_k: int,
) -> pd.DataFrame:
    keep_bases = bm25_bases[bm25_bases["rank"] <= top_k][["query_id", "base"]].drop_duplicates().copy()
    keep_bases["keep"] = True

    extra = full_candidates[full_candidates["source"].eq("broad_court_prefix")].copy()
    extra["base"] = extra["citation"].map(lambda citation: docket_base(citation, prefix))
    extra = extra.merge(keep_bases, on=["query_id", "base"], how="inner")
    extra = extra[base_candidates.columns]

    out = pd.concat([base_candidates, extra], ignore_index=True)
    out = out.drop_duplicates(["query_id", "citation", "source"], keep="first")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--full-candidates", type=Path, required=True)
    parser.add_argument("--bm25-bases", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_candidates = pd.read_csv(args.base_candidates)
    full_candidates = pd.read_csv(args.full_candidates)
    bm25_bases = pd.read_csv(args.bm25_bases)
    out = augment_candidates(base_candidates, full_candidates, bm25_bases, args.prefix, args.top_k)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    before = base_candidates.groupby("query_id")["citation"].nunique()
    after = out.groupby("query_id")["citation"].nunique()
    print(f"wrote={args.output}")
    print(f"rows_before={len(base_candidates)} rows_after={len(out)} kept={len(out) / len(base_candidates):.4f}")
    print(f"mean_unique_before={before.mean():.2f} mean_unique_after={after.mean():.2f}")
    print(out["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
