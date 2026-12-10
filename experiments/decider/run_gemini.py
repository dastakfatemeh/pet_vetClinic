"""
Score the 445 evaluation messages with Google's Gemini Decisions API (gemini-decision-1).

Announced 2026-11-11 (blog.google/.../gemini-decisions-api). Closed weights, hosted only.
POST https://generativelanguage.googleapis.com/v1beta/decisions with header x-goog-api-key.

The request is close to Jev's System One format, with three differences that this script bridges:
- There is no `state`. The docs say to send structured state as a JSON string in `input`, so the
  Jev state {"owner_message": text} is sent JSON-encoded, and the questions still refer to `owner_message`.
- Question keys must match [A-Za-z0-9_-]+, so "has::digestive issues" is sent as "has__digestive_issues"
  and mapped back.
- Usage is reported as usage.total_input_tokens.
The 7 questions are otherwise the Jev experiment's, verbatim (common.build_systemone_questions).

Needs GEMINI_API_KEY in .env (never printed); a Google AI Studio key from https://aistudio.google.com/api-keys.
Free tier: input is free, but Google uses free-tier content to improve its products. Paid: $0.10 per M input tokens.

Usage (from the project root):
    python experiments/decider/run_gemini.py --limit 5                 # smoke test
    python experiments/decider/run_gemini.py                           # all messages
    python experiments/decider/compare_deciders.py report \
        --pred clef=experiments/decider/inputs/clef_job.log \
        --pred gem=experiments/decider/inputs/gem_predictions.csv

Output: experiments/decider/inputs/gem_predictions.csv (git-ignored), columns gem_label, gem_conf, gem_emergency,
gem_has::<condition>, gem_ms (network round trip, 7 questions), gem_tokens.
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from common import CONDITIONS, build_systemone_questions  # noqa: E402

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
PREFIX = "gem"
RETRY_STATUS = (429, 500, 502, 503, 504)


def api_key_for(key: str) -> str:
    """'has::digestive issues' -> 'has__digestive_issues' (Gemini allows only [A-Za-z0-9_-] in keys)."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", key)


async def score(texts: pd.DataFrame, key: str, model: str, concurrency: int) -> pd.DataFrame:
    jev_questions = build_systemone_questions()
    questions = {api_key_for(k): q for k, q in jev_questions.items()}
    assert len(questions) == len(jev_questions), "question keys collide after renaming"
    semaphore = asyncio.Semaphore(concurrency)
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=60, headers=headers) as client:

        async def ask(row_id: int, text: str) -> dict:
            body = {"model": model, "input": json.dumps({"owner_message": text}), "questions": questions}
            async with semaphore:
                for attempt in range(6):
                    t0 = time.perf_counter()
                    try:
                        response = await client.post(URL, json=body)
                    except httpx.TransportError:
                        if attempt == 5:
                            raise
                        await asyncio.sleep(2**attempt)
                        continue
                    ms = (time.perf_counter() - t0) * 1000
                    if response.status_code not in RETRY_STATUS:
                        break
                    await asyncio.sleep(2**attempt)
            if response.status_code >= 400:
                raise RuntimeError(f"row {row_id}: HTTP {response.status_code}: {response.text[:300]}")
            data = response.json()
            answers = data["answers"]
            condition = answers["condition"]
            row = {
                "row_id": row_id,
                f"{PREFIX}_label": condition["choice"],
                f"{PREFIX}_conf": condition["probabilities"][condition["choice"]],
                f"{PREFIX}_emergency": answers["emergency"]["noul"],
                f"{PREFIX}_ms": ms,
                f"{PREFIX}_tokens": (data.get("usage") or {}).get("total_input_tokens"),
            }
            for c in CONDITIONS:
                row[f"{PREFIX}_has::{c}"] = answers[api_key_for(f"has::{c}")]["noul"]
            return row

        rows = await asyncio.gather(*(ask(r, t) for r, t in zip(texts["row_id"], texts["text"])))
    return pd.DataFrame(rows).sort_values("row_id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default=str(HERE / "inputs" / "texts.csv"))
    parser.add_argument("--model", default="gemini-decision-1")
    parser.add_argument("--limit", type=int, help="score only the first N messages")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Missing GEMINI_API_KEY in .env (Google AI Studio key: https://aistudio.google.com/api-keys)")

    texts = pd.read_csv(args.inputs)
    if args.limit:
        texts = texts.head(args.limit)
    print(f"scoring {len(texts)} messages with {args.model} at {URL}")
    t0 = time.perf_counter()
    preds = asyncio.run(score(texts, key, args.model, args.concurrency))
    elapsed = time.perf_counter() - t0

    out = Path(args.inputs).with_name(f"{PREFIX}_predictions.csv")
    preds.to_csv(out, index=False)
    tokens = preds[f"{PREFIX}_tokens"].dropna()
    print(
        f"done in {elapsed:.0f} s: median latency {statistics.median(preds[f'{PREFIX}_ms']):.0f} ms (7 questions), "
        f"{int(tokens.sum()):,} input tokens (about ${tokens.sum() / 1e6 * 0.10:.4f} at the paid price)"
    )
    print(f"predictions: {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
