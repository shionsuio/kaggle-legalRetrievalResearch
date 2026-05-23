import argparse
import re
from pathlib import Path

import pandas as pd


DEFAULT_CODE_CAPS = {
    "ATSG": 200,
    "BGG": 350,
    "BV": 120,
    "IPRG": 300,
    "IVG": 450,
    "OR": 1600,
    "SchKG": 400,
    "StBOG": 120,
    "StGB": 1300,
    "StPO": 1500,
    "ZGB": 2600,
    "ZPO": 1000,
}


def citation_code(citation: str) -> str | None:
    match = re.search(r"\s([A-ZÄÖÜ][A-ZÄÖÜa-zäöü0-9/.-]{1,})$", str(citation))
    return match.group(1) if match else None


def parse_caps(values: list[str]) -> dict[str, int]:
    caps = dict(DEFAULT_CODE_CAPS)
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected CODE=N, got {value!r}")
        code, raw = value.split("=", 1)
        caps[code] = int(raw)
    return caps


def compress_articles(candidates: pd.DataFrame, caps: dict[str, int], default_cap: int) -> pd.DataFrame:
    df = candidates.copy()
    df["code"] = df["citation"].map(citation_code)

    keep = pd.Series(True, index=df.index)
    broad = df["source"].eq("broad_code_all")
    cap_for_row = df["code"].map(caps).fillna(default_cap)
    keep.loc[broad] = df.loc[broad, "rank"].le(cap_for_row.loc[broad])

    out = df.loc[keep].drop(columns=["code"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--default-cap", type=int, default=800)
    parser.add_argument("--cap", action="append", default=[], help="Override per-code cap, e.g. ZGB=2600")
    args = parser.parse_args()

    candidates = pd.read_csv(args.input)
    caps = parse_caps(args.cap)
    compressed = compress_articles(candidates, caps, args.default_cap)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    compressed.to_csv(args.output, index=False)

    before = candidates.groupby("query_id")["citation"].nunique()
    after = compressed.groupby("query_id")["citation"].nunique()
    print(f"wrote={args.output}")
    print(f"rows_before={len(candidates)} rows_after={len(compressed)} kept={len(compressed) / len(candidates):.4f}")
    print(f"mean_unique_before={before.mean():.2f} mean_unique_after={after.mean():.2f}")
    print("source_counts_after")
    print(compressed["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
