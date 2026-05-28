import argparse
from pathlib import Path

import pandas as pd


def split_preds(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def load_submission(path: Path) -> dict[str, list[str]]:
    df = pd.read_csv(path)
    return {row.query_id: split_preds(row.predicted_citations) for row in df.itertuples(index=False)}


def ensemble_rrf(
    base: dict[str, list[str]],
    extra: dict[str, list[str]],
    output_k: int,
    base_weight: float,
    extra_weight: float,
    rrf_k: int,
) -> pd.DataFrame:
    rows = []
    for query_id, base_preds in base.items():
        scores: dict[str, float] = {}
        first_seen: dict[str, tuple[int, str]] = {}
        for source_name, preds, weight in (
            ("base", base_preds, base_weight),
            ("extra", extra.get(query_id, []), extra_weight),
        ):
            for rank, citation in enumerate(preds, 1):
                scores[citation] = scores.get(citation, 0.0) + weight / (rrf_k + rank)
                first_seen.setdefault(citation, (rank, source_name))

        ordered = sorted(
            scores,
            key=lambda citation: (-scores[citation], first_seen[citation][0], citation),
        )
        rows.append({"query_id": query_id, "predicted_citations": ";".join(ordered[:output_k])})
    return pd.DataFrame(rows)


def ensemble_keep_base_fill(
    base: dict[str, list[str]],
    extra: dict[str, list[str]],
    base_keep: int,
    output_k: int,
) -> pd.DataFrame:
    rows = []
    for query_id, base_preds in base.items():
        picked = list(base_preds[:base_keep])
        seen = set(picked)
        for citation in extra.get(query_id, []):
            if citation not in seen:
                picked.append(citation)
                seen.add(citation)
            if len(picked) >= output_k:
                break
        for citation in base_preds[base_keep:]:
            if citation not in seen:
                picked.append(citation)
                seen.add(citation)
            if len(picked) >= output_k:
                break
        rows.append({"query_id": query_id, "predicted_citations": ";".join(picked[:output_k])})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["rrf", "fill"], default="rrf")
    parser.add_argument("--output-k", type=int, default=13)
    parser.add_argument("--base-weight", type=float, default=3.0)
    parser.add_argument("--extra-weight", type=float, default=1.0)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--base-keep", type=int, default=10)
    args = parser.parse_args()

    base = load_submission(args.base)
    extra = load_submission(args.extra)
    if args.mode == "rrf":
        out = ensemble_rrf(base, extra, args.output_k, args.base_weight, args.extra_weight, args.rrf_k)
    else:
        out = ensemble_keep_base_fill(base, extra, args.base_keep, args.output_k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"wrote={args.output}")
    counts = out["predicted_citations"].map(lambda s: 0 if not s else s.count(";") + 1)
    print(f"mean_pred_count={counts.mean():.3f}")


if __name__ == "__main__":
    main()
