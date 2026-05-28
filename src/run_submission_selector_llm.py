import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


SYSTEM_PROMPT = """You are selecting final Swiss legal citations for a retrieval competition.

Given:
- one English legal query
- a coarse legal category
- some locked predictions that must stay
- additional candidate citations with source labels and short text snippets

Your task:
- pick the best additional citations so the final set is high precision
- prioritize issue alignment and concrete legal fit over generic appellate procedure
- be conservative
- do not invent citations
- return JSON only

Output format:
{"selected_citations":["X","Y",...]}
"""


def build_user_prompt(record: dict, max_candidates: int) -> str:
    compact = {
        "query_id": record["query_id"],
        "category": record["category"],
        "target_total": record["target_total"],
        "query": record["query"],
        "locked_predictions": record["locked_predictions"],
        "candidate_citations": record["candidate_citations"][:max_candidates],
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


def parse_selected_citations(text: str) -> list[str]:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    obj = json.loads(text)
    return [str(value) for value in obj.get("selected_citations", []) if str(value).strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--max-candidates", type=int, default=24)
    parser.add_argument("--max-select", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is not set")

    outputs = []
    records = [json.loads(line) for line in args.input.open(encoding="utf-8")]
    for idx, record in enumerate(records, 1):
        user = build_user_prompt(record, args.max_candidates)
        raw = call_anthropic(api_key, args.model, SYSTEM_PROMPT, user, args.max_tokens, args.temperature)
        selected = parse_selected_citations(raw)
        allowed = {str(item["citation"]) for item in record.get("candidate_citations", [])[: args.max_candidates]}
        selected = [citation for citation in selected if citation in allowed][: args.max_select]
        outputs.append(
            {
                "query_id": record["query_id"],
                "selected_citations": selected,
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
