import argparse
import json
from pathlib import Path

import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--selected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-total", type=int, default=13)
    args = parser.parse_args()

    payload_map = {row["query_id"]: row for row in load_jsonl(args.payload)}
    selected_map = {row["query_id"]: row for row in load_jsonl(args.selected)}

    rows = []
    for query_id, payload in payload_map.items():
        picked = list(payload["locked_predictions"])
        seen = set(picked)
        extra_order = [item["citation"] for item in payload.get("candidate_citations", [])]

        for citation in selected_map.get(query_id, {}).get("selected_citations", []):
            if citation not in seen:
                picked.append(citation)
                seen.add(citation)
            if len(picked) >= args.target_total:
                break

        for citation in extra_order:
            if citation not in seen:
                picked.append(citation)
                seen.add(citation)
            if len(picked) >= args.target_total:
                break

        rows.append({"query_id": query_id, "predicted_citations": ";".join(picked[: args.target_total])})

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
