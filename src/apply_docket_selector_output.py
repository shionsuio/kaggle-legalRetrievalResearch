import argparse
import json
import re
from pathlib import Path

import pandas as pd


def docket_base(citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", str(citation))
    return match.group(1) if match else None


def load_selected(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.open(encoding="utf-8"):
        obj = json.loads(line)
        for base in obj.get("selected_bases", []):
            rows.append({"query_id": obj["query_id"], "base": str(base)})
    return pd.DataFrame(rows).drop_duplicates() if rows else pd.DataFrame(columns=["query_id", "base"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-candidates", type=Path, required=True)
    parser.add_argument("--full-candidates", type=Path, required=True)
    parser.add_argument("--selector-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_candidates = pd.read_csv(args.base_candidates)
    full_candidates = pd.read_csv(args.full_candidates)
    selected = load_selected(args.selector_output)

    if selected.empty:
        out = base_candidates.copy()
    else:
        extra = full_candidates[full_candidates["source"].eq("broad_court_prefix")].copy()
        extra["base"] = extra["citation"].map(docket_base)
        extra = extra.merge(selected, on=["query_id", "base"], how="inner")
        extra = extra[base_candidates.columns]
        out = pd.concat([base_candidates, extra], ignore_index=True)
        out = out.drop_duplicates(["query_id", "citation", "source"], keep="first")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    print(f"mean_unique_before={base_candidates.groupby('query_id')['citation'].nunique().mean():.2f}")
    print(f"mean_unique_after={out.groupby('query_id')['citation'].nunique().mean():.2f}")


if __name__ == "__main__":
    main()
