import argparse
import re
from pathlib import Path

import pandas as pd


PROFILES = {
    "category_tuned": {
        "1B_": 5200,
        "2C_": 6000,
        "4A_": 5000,
        "5A_": 7000,
        "6B_": 10000,
        "7B_": 2500,
        "8C_": 7000,
        "9C_": 5200,
    },
    "rescue": {
        "1B_": 5200,
        "2C_": 6000,
        "4A_": 5000,
        "5A_": 7000,
        "6B_": 14000,
        "7B_": 2500,
        "8C_": 7000,
        "9C_": 5200,
    },
    "balanced": {
        "1B_": 4000,
        "2C_": 5000,
        "4A_": 4000,
        "5A_": 5000,
        "6B_": 10000,
        "7B_": 2000,
        "8C_": 5000,
        "9C_": 4500,
    },
    "aggressive": {
        "1B_": 2500,
        "2C_": 3500,
        "4A_": 2500,
        "5A_": 3500,
        "6B_": 7000,
        "7B_": 1500,
        "8C_": 3500,
        "9C_": 3000,
    },
}


def docket_prefix(citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_)", str(citation))
    return match.group(1) if match else None


def docket_base(citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", str(citation))
    return match.group(1) if match else None


def parse_overrides(values: list[str]) -> dict[str, int]:
    caps = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected PREFIX=N, got {value!r}")
        key, raw = value.split("=", 1)
        caps[key] = int(raw)
    return caps


def compress_docket_bases(candidates: pd.DataFrame, caps: dict[str, int], default_cap: int) -> pd.DataFrame:
    df = candidates.copy()
    docket = df["source"].eq("broad_court_prefix")
    docket_df = df.loc[docket, ["query_id", "citation", "rank"]].copy()
    docket_df["prefix"] = docket_df["citation"].map(docket_prefix)
    docket_df["base"] = docket_df["citation"].map(docket_base)

    base_min = (
        docket_df.groupby(["query_id", "prefix", "base"], as_index=False)["rank"]
        .min()
        .rename(columns={"rank": "base_rank"})
        .sort_values(["query_id", "prefix", "base_rank", "base"])
    )
    base_min["base_pos"] = base_min.groupby(["query_id", "prefix"]).cumcount() + 1
    base_min["cap"] = base_min["prefix"].map(caps).fillna(default_cap)
    keep_bases = base_min.loc[base_min["base_pos"] <= base_min["cap"], ["query_id", "base"]]
    keep_bases["keep_base"] = True

    docket_df = docket_df.merge(keep_bases, on=["query_id", "base"], how="left")
    keep = pd.Series(True, index=df.index)
    keep.loc[docket] = docket_df["keep_base"].fillna(False).astype(bool).to_numpy()
    return df.loc[keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="balanced")
    parser.add_argument("--default-cap", type=int, default=4000)
    parser.add_argument("--cap", action="append", default=[], help="Override per docket prefix, e.g. 4A_=5000")
    args = parser.parse_args()

    caps = dict(PROFILES[args.profile])
    caps.update(parse_overrides(args.cap))

    candidates = pd.read_csv(args.input)
    compressed = compress_docket_bases(candidates, caps, args.default_cap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compressed.to_csv(args.output, index=False)

    before = candidates.groupby("query_id")["citation"].nunique()
    after = compressed.groupby("query_id")["citation"].nunique()
    print(f"wrote={args.output}")
    print(f"profile={args.profile}")
    print(f"rows_before={len(candidates)} rows_after={len(compressed)} kept={len(compressed) / len(candidates):.4f}")
    print(f"mean_unique_before={before.mean():.2f} mean_unique_after={after.mean():.2f}")
    print(compressed["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
