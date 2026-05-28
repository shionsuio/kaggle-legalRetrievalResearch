import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


def docket_base(citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_[0-9]+/[0-9]{4})", str(citation))
    return match.group(1) if match else None


def docket_prefix(base_or_citation: str) -> str | None:
    match = re.match(r"([1-9][A-Z]_)", str(base_or_citation))
    return match.group(1) if match else None


def normalize_spaces(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).replace("\u2011", "-")).strip()


def load_base_members(candidates: pd.DataFrame) -> tuple[dict[tuple[str, str], list[str]], dict[tuple[str, str], int]]:
    docket = candidates[candidates["source"].eq("broad_court_prefix")].copy()
    docket["base"] = docket["citation"].map(docket_base)
    grouped = docket.groupby(["query_id", "base"])["citation"]
    members = grouped.apply(lambda s: sorted(set(map(str, s)))).to_dict()
    counts = grouped.nunique().to_dict()
    return members, counts


def load_base_sets(candidates: pd.DataFrame) -> dict[tuple[str, str], set[str]]:
    docket = candidates[candidates["source"].eq("broad_court_prefix")].copy()
    docket["base"] = docket["citation"].map(docket_base)
    docket["prefix"] = docket["base"].map(docket_prefix)
    grouped = docket.groupby(["query_id", "prefix"])["base"].apply(lambda s: set(x for x in s.dropna().astype(str)))
    return grouped.to_dict()


def load_categories(path: Path | None) -> dict[str, list[dict[str, str]]]:
    if path is None or not path.exists():
        return {}
    df = pd.read_csv(path)
    out: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in df.itertuples(index=False):
        out[row.query_id].append(
            {
                "category": getattr(row, "category", ""),
                "score": getattr(row, "score", ""),
                "codes": getattr(row, "codes", ""),
                "bge_series": getattr(row, "bge_series", ""),
                "docket_prefixes": getattr(row, "docket_prefixes", ""),
                "keywords_de": getattr(row, "keywords_de", ""),
            }
        )
    return out


def build_snippets(courts_path: Path, needed_bases: set[str], max_chars: int, chunksize: int) -> dict[str, str]:
    snippets: dict[str, str] = {}
    if not needed_bases:
        return snippets
    for chunk in pd.read_csv(courts_path, usecols=["citation", "text"], chunksize=chunksize):
        chunk["base"] = chunk["citation"].map(docket_base)
        chunk = chunk[chunk["base"].isin(needed_bases)]
        if chunk.empty:
            continue
        for row in chunk.itertuples(index=False):
            base = row.base
            if base in snippets:
                continue
            text = normalize_spaces(row.text)
            if text:
                snippets[base] = text[:max_chars]
        if len(snippets) == len(needed_bases):
            break
    return snippets


def base_record(
    base: str,
    bm25_rank: int | None,
    member_counts: dict[tuple[str, str], int],
    member_lists: dict[tuple[str, str], list[str]],
    snippets: dict[str, str],
    query_id: str,
) -> dict[str, object]:
    key = (query_id, base)
    members = member_lists.get(key, [])
    return {
        "base": base,
        "prefix": docket_prefix(base) or "",
        "bm25_rank": bm25_rank,
        "branch_count": int(member_counts.get(key, 0)),
        "sample_citations": members[:5],
        "snippet": snippets.get(base, ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--full-candidates", type=Path, required=True)
    parser.add_argument("--reduced-candidates", type=Path, required=True)
    parser.add_argument("--courts", type=Path, default=Path("data/court_considerations.csv"))
    parser.add_argument("--categories", type=Path)
    parser.add_argument("--bm25-dir", type=Path, default=Path("reports"))
    parser.add_argument("--bm25-top-k", type=int, default=250)
    parser.add_argument("--snippet-chars", type=int, default=700)
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--jsonl-output", type=Path, required=True)
    args = parser.parse_args()

    queries = pd.read_csv(args.queries)
    full = pd.read_csv(args.full_candidates)
    reduced = pd.read_csv(args.reduced_candidates)
    categories = load_categories(args.categories)

    full_sets = load_base_sets(full)
    reduced_sets = load_base_sets(reduced)
    member_lists, member_counts = load_base_members(full)

    summaries = []
    slice_specs: list[dict[str, object]] = []
    needed_bases: set[str] = set()

    for row in queries.itertuples(index=False):
        query_id = row.query_id
        query = row.query
        prefixes = sorted({prefix for qid, prefix in full_sets if qid == query_id})
        for prefix in prefixes:
            full_bases = full_sets.get((query_id, prefix), set())
            reduced_bases = reduced_sets.get((query_id, prefix), set())
            dropped = full_bases - reduced_bases
            if not dropped:
                continue

            bm25_path = args.bm25_dir / f"val_{prefix[:-1].lower()}_base_bm25.csv"
            if not bm25_path.exists():
                continue
            bm25 = pd.read_csv(bm25_path)
            bm25 = bm25[(bm25["query_id"].eq(query_id)) & (bm25["rank"] <= args.bm25_top_k)].copy()
            bm25["base"] = bm25["base"].astype(str)
            bm25 = bm25[bm25["base"].isin(full_bases)]
            dropped_ranked = bm25[~bm25["base"].isin(reduced_bases)].copy()

            kept_ranked = bm25[bm25["base"].isin(reduced_bases)].copy()
            kept_bases = kept_ranked["base"].drop_duplicates().tolist()
            dropped_bases = dropped_ranked["base"].drop_duplicates().tolist()
            if not dropped_bases:
                continue

            needed_bases.update(kept_bases)
            needed_bases.update(dropped_bases)

            summaries.append(
                {
                    "query_id": query_id,
                    "prefix": prefix,
                    "full_bases": len(full_bases),
                    "reduced_bases": len(reduced_bases),
                    "dropped_bases": len(dropped),
                    "bm25_candidate_bases": len(dropped_bases),
                    "categories": "|".join(item["category"] for item in categories.get(query_id, [])),
                }
            )
            slice_specs.append(
                {
                    "query_id": query_id,
                    "query": query,
                    "prefix": prefix,
                    "kept_bases": kept_bases,
                    "dropped_bases": dropped_bases,
                }
            )

    snippets = build_snippets(args.courts, needed_bases, args.snippet_chars, args.chunksize)

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).sort_values(["query_id", "prefix"]).to_csv(args.summary_output, index=False)

    args.jsonl_output.parent.mkdir(parents=True, exist_ok=True)
    with args.jsonl_output.open("w", encoding="utf-8") as fh:
        for spec in sorted(slice_specs, key=lambda item: (item["query_id"], item["prefix"])):
            prefix = str(spec["prefix"])
            bm25_path = args.bm25_dir / f"val_{prefix[:-1].lower()}_base_bm25.csv"
            bm25 = pd.read_csv(bm25_path)
            bm25_q = bm25[bm25["query_id"].eq(spec["query_id"])].copy()
            bm25_map = {str(row.base): int(row.rank) for row in bm25_q.itertuples(index=False)}
            payload = {
                "query_id": spec["query_id"],
                "query": spec["query"],
                "prefix": prefix,
                "categories": categories.get(spec["query_id"], []),
                "kept_bases": [
                    base_record(base, bm25_map.get(base), member_counts, member_lists, snippets, spec["query_id"])
                    for base in spec["kept_bases"]
                ],
                "dropped_candidate_bases": [
                    base_record(base, bm25_map.get(base), member_counts, member_lists, snippets, spec["query_id"])
                    for base in spec["dropped_bases"]
                ],
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    print(f"wrote_summary={args.summary_output}")
    print(f"wrote_jsonl={args.jsonl_output}")
    print(f"slices={len(slice_specs)} needed_bases={len(needed_bases)}")


if __name__ == "__main__":
    main()
