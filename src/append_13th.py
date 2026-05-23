import argparse
from pathlib import Path

import pandas as pd


def split(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def append_one(base_path: Path, source_path: Path, output_path: Path) -> None:
    base = pd.read_csv(base_path)
    source = pd.read_csv(source_path)
    source_map = dict(zip(source["query_id"], source["predicted_citations"].map(split)))
    rows = []
    added = []
    for row in base.itertuples(index=False):
        preds = split(row.predicted_citations)
        seen = set(preds)
        extra = ""
        for candidate in source_map.get(row.query_id, []):
            if candidate not in seen:
                preds.append(candidate)
                extra = candidate
                break
        rows.append({"query_id": row.query_id, "predicted_citations": ";".join(preds)})
        added.append({"query_id": row.query_id, "added": extra, "n_pred": len(preds)})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)
    diagnostics = output_path.with_suffix(".added.csv")
    pd.DataFrame(added).to_csv(diagnostics, index=False)
    print(f"wrote={output_path}")
    print(f"wrote_added={diagnostics}")
    print(pd.DataFrame(added)["added"].value_counts().head(10).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    append_one(args.base, args.source, args.output)


if __name__ == "__main__":
    main()
