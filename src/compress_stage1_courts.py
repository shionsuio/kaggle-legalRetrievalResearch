import argparse
import re
from pathlib import Path

import pandas as pd


PROFILES = {
    "category_safe": {
        "bge": {"I": 12000, "II": 4000, "III": 23000, "IV": 12000, "V": 23000},
        "docket": {
            "1B_": 70000,
            "2C_": 125000,
            "4A_": 90000,
            "5A_": 105000,
            "6B_": 280000,
            "7B_": 45000,
            "8C_": 105000,
            "9C_": 70000,
        },
    },
    "lean": {
        "bge": {"I": 12000, "II": 5000, "III": 23000, "IV": 12000, "V": 23000},
        "docket": {
            "1B_": 70000,
            "2C_": 130000,
            "4A_": 90000,
            "5A_": 110000,
            "6B_": 300000,
            "7B_": 45000,
            "8C_": 110000,
            "9C_": 75000,
        },
    },
    "conservative": {
        "bge": {"I": 12000, "II": 20000, "III": 23000, "IV": 12000, "V": 23000},
        "docket": {
            "1B_": 70000,
            "2C_": 130000,
            "4A_": 90000,
            "5A_": 110000,
            "6B_": 300000,
            "7B_": 45000,
            "8C_": 110000,
            "9C_": 75000,
        },
    },
    "balanced": {
        "bge": {"I": 10000, "II": 15000, "III": 18000, "IV": 10000, "V": 18000},
        "docket": {
            "1B_": 50000,
            "2C_": 100000,
            "4A_": 80000,
            "5A_": 80000,
            "6B_": 150000,
            "7B_": 35000,
            "8C_": 90000,
            "9C_": 60000,
        },
    },
    "aggressive": {
        "bge": {"I": 8000, "II": 10000, "III": 12000, "IV": 8000, "V": 12000},
        "docket": {
            "1B_": 30000,
            "2C_": 70000,
            "4A_": 50000,
            "5A_": 50000,
            "6B_": 80000,
            "7B_": 25000,
            "8C_": 70000,
            "9C_": 50000,
        },
    },
}


def bge_series(citation: str) -> str | None:
    match = re.match(r"BGE\s+\d+\s+([IVX]+)\s+\d+", str(citation))
    return match.group(1) if match else None


def docket_prefix(citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_)", str(citation))
    return match.group(1) if match else None


def parse_overrides(values: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    bge_caps: dict[str, int] = {}
    docket_caps: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected KEY=N, got {value!r}")
        key, raw = value.split("=", 1)
        cap = int(raw)
        if key.startswith("BGE:"):
            bge_caps[key.removeprefix("BGE:")] = cap
        elif key.startswith("DOCKET:"):
            docket_caps[key.removeprefix("DOCKET:")] = cap
        else:
            raise ValueError(f"Expected BGE:SERIES=N or DOCKET:PREFIX=N, got {value!r}")
    return bge_caps, docket_caps


def compress_courts(
    candidates: pd.DataFrame,
    bge_caps: dict[str, int],
    docket_caps: dict[str, int],
    default_bge_cap: int,
    default_docket_cap: int,
) -> pd.DataFrame:
    df = candidates.copy()
    keep = pd.Series(True, index=df.index)

    bge = df["source"].eq("broad_bge_roman")
    bge_key = df.loc[bge, "citation"].map(bge_series)
    bge_cap = bge_key.map(bge_caps).fillna(default_bge_cap)
    keep.loc[bge] = df.loc[bge, "rank"].le(bge_cap)

    docket = df["source"].eq("broad_court_prefix")
    docket_key = df.loc[docket, "citation"].map(docket_prefix)
    docket_cap = docket_key.map(docket_caps).fillna(default_docket_cap)
    keep.loc[docket] = df.loc[docket, "rank"].le(docket_cap)

    return df.loc[keep]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="balanced")
    parser.add_argument("--default-bge-cap", type=int, default=12000)
    parser.add_argument("--default-docket-cap", type=int, default=50000)
    parser.add_argument("--cap", action="append", default=[], help="Override, e.g. BGE:III=18000 or DOCKET:1B_=50000")
    args = parser.parse_args()

    profile = PROFILES[args.profile]
    bge_caps = dict(profile["bge"])
    docket_caps = dict(profile["docket"])
    bge_overrides, docket_overrides = parse_overrides(args.cap)
    bge_caps.update(bge_overrides)
    docket_caps.update(docket_overrides)

    candidates = pd.read_csv(args.input)
    compressed = compress_courts(
        candidates,
        bge_caps=bge_caps,
        docket_caps=docket_caps,
        default_bge_cap=args.default_bge_cap,
        default_docket_cap=args.default_docket_cap,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    compressed.to_csv(args.output, index=False)

    before = candidates.groupby("query_id")["citation"].nunique()
    after = compressed.groupby("query_id")["citation"].nunique()
    print(f"wrote={args.output}")
    print(f"profile={args.profile}")
    print(f"rows_before={len(candidates)} rows_after={len(compressed)} kept={len(compressed) / len(candidates):.4f}")
    print(f"mean_unique_before={before.mean():.2f} mean_unique_after={after.mean():.2f}")
    print("source_counts_after")
    print(compressed["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
