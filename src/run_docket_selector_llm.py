import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


SYSTEM_PROMPT = """You are selecting Swiss Federal Supreme Court docket bases for a legal retrieval system.

Given:
- an English legal query
- coarse legal categories
- a docket prefix family such as 1B_, 4A_, 6B_, 8C_
- bases already kept by rule-based retrieval
- dropped candidate bases with BM25 ranks, sample citations, and snippets

Your task:
- choose the dropped candidate bases that are most likely relevant to the query
- be conservative: select only bases with real topical/legal alignment
- prefer candidates whose snippet facts, procedure, and issue match the query
- do not invent bases
- return only JSON

Output format:
{"selected_bases":["X","Y",...]}
"""


def build_user_prompt(record: dict, max_kept: int, max_candidates: int, max_select: int) -> str:
    kept = record["kept_bases"][:max_kept]
    dropped = record["dropped_candidate_bases"][:max_candidates]
    compact = {
        "query_id": record["query_id"],
        "prefix": record["prefix"],
        "max_select": max_select,
        "query": record["query"],
        "categories": record.get("categories", []),
        "already_kept_examples": kept,
        "candidate_bases": dropped,
    }
    return json.dumps(compact, ensure_ascii=False)


def call_anthropic(api_key: str, model: str, system: str, user: str, max_tokens: int, temperature: float) -> str:
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=data,
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    parts = payload.get("content", [])
    text = "".join(part.get("text", "") for part in parts if part.get("type") == "text")
    return text


def call_with_retry(
    api_key: str,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    max_retries: int,
    retry_sleep: float,
) -> str:
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return call_anthropic(api_key, model, system, user, max_tokens, temperature)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code != 429 or attempt >= max_retries:
                raise
            wait = retry_sleep * (2 ** attempt)
            time.sleep(wait)
        except urllib.error.URLError as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            wait = retry_sleep * (2 ** attempt)
            time.sleep(wait)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("unreachable")


def parse_selected_bases(text: str) -> list[str]:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    obj = json.loads(text)
    values = obj.get("selected_bases", [])
    return [str(value) for value in values if str(value).strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--max-kept", type=int, default=12)
    parser.add_argument("--max-candidates", type=int, default=120)
    parser.add_argument("--max-select", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int)
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is not set")

    all_records = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    start = max(args.start_index, 1)
    end = args.end_index if args.end_index is not None else len(all_records)
    records = all_records[start - 1 : end]
    outputs = []
    done = {}
    if args.resume and args.output.exists():
        for line in args.output.open(encoding="utf-8"):
            row = json.loads(line)
            outputs.append(row)
            if not str(row.get("raw_response", "")).startswith("ERROR:"):
                done[(row["query_id"], row["prefix"])] = row
    for idx, record in enumerate(records, start):
        key = (record["query_id"], record["prefix"])
        if key in done:
            print(f"{idx}/{end} query_id={record['query_id']} prefix={record['prefix']} skipped=resume")
            continue
        user = build_user_prompt(record, args.max_kept, args.max_candidates, args.max_select)
        try:
            raw = call_with_retry(
                api_key,
                args.model,
                SYSTEM_PROMPT,
                user,
                args.max_tokens,
                args.temperature,
                args.max_retries,
                args.retry_sleep,
            )
            selected = parse_selected_bases(raw)
            allowed = {item["base"] for item in record["dropped_candidate_bases"][: args.max_candidates]}
            selected = [base for base in selected if base in allowed][: args.max_select]
            outputs.append(
                {
                    "query_id": record["query_id"],
                    "prefix": record["prefix"],
                    "selected_bases": selected,
                    "n_selected": len(selected),
                    "raw_response": raw,
                }
            )
            print(f"{idx}/{end} query_id={record['query_id']} prefix={record['prefix']} selected={len(selected)}")
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError) as exc:
            outputs.append(
                {
                    "query_id": record["query_id"],
                    "prefix": record["prefix"],
                    "selected_bases": [],
                    "n_selected": 0,
                    "raw_response": f"ERROR: {exc}",
                }
            )
            print(f"{idx}/{end} query_id={record['query_id']} prefix={record['prefix']} error={exc}")
        if args.sleep_seconds > 0 and idx < end:
            time.sleep(args.sleep_seconds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in outputs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
