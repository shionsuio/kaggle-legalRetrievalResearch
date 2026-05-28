import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


SYSTEM_PROMPT = """You are selecting Swiss Federal Supreme Court case-law bases for a legal retrieval system.

Given:
- an English legal query
- the coarse category
- a few article predictions already kept
- some court bases already kept
- additional candidate court bases with scores, sample citations, and snippets

Your task:
- choose only candidate court bases that are genuinely relevant
- focus on procedure, legal issue, and factual alignment
- be conservative
- do not invent bases
- return JSON only

Output format:
{"selected_bases":["X","Y",...]}
"""


def build_user_prompt(record: dict, max_articles: int, max_kept: int, max_candidates: int, max_select: int) -> str:
    compact = {
        "query_id": record["query_id"],
        "category": record["category"],
        "max_select": max_select,
        "query": record["query"],
        "article_context": record.get("article_context", [])[:max_articles],
        "already_kept_court_bases": record.get("kept_court_bases", [])[:max_kept],
        "candidate_court_bases": record.get("candidate_court_bases", [])[:max_candidates],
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
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return "".join(part.get("text", "") for part in payload.get("content", []) if part.get("type") == "text")


def parse_selected_bases(text: str) -> list[str]:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    obj = json.loads(text)
    return [str(value) for value in obj.get("selected_bases", []) if str(value).strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--max-articles", type=int, default=6)
    parser.add_argument("--max-kept", type=int, default=10)
    parser.add_argument("--max-candidates", type=int, default=80)
    parser.add_argument("--max-select", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is not set")

    outputs = []
    records = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    for idx, record in enumerate(records, 1):
        user = build_user_prompt(record, args.max_articles, args.max_kept, args.max_candidates, args.max_select)
        raw = call_anthropic(api_key, args.model, SYSTEM_PROMPT, user, args.max_tokens, args.temperature)
        selected = parse_selected_bases(raw)
        allowed = {str(item["base"]) for item in record.get("candidate_court_bases", [])[: args.max_candidates]}
        selected = [base for base in selected if base in allowed][: args.max_select]
        outputs.append(
            {
                "query_id": record["query_id"],
                "selected_bases": selected,
                "n_selected": len(selected),
                "raw_response": raw,
            }
        )
        print(f"{idx}/{len(records)} query_id={record['query_id']} selected={len(selected)}")
        if args.sleep_seconds > 0 and idx < len(records):
            time.sleep(args.sleep_seconds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in outputs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
