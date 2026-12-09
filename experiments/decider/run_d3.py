"""
Score the 445 evaluation messages with the vLLM Semantic Router's hosted d3 decision models.

    vllm-sr/d3-ultra   26B, Apache-2.0 weights (huggingface.co/vllm-sr/d3-ultra), released 2026-10-26
    vllm-sr/d3-flash   9B, the smaller sibling

The free API at https://app.vllm-sr.ai/v1/systemone takes {model, state, questions} and returns
{model, answers, usage}, like Jev, Clef and d1. Two differences: `state` is a string, so the Jev
state {"owner_message": text} is sent JSON-encoded, and every answer also carries a `type` field.
The 7 questions are the Jev experiment's, verbatim (common.build_systemone_questions).

Needs VLLM_SR_API_KEY in .env (never printed). Keys are free (one click at https://app.vllm-sr.ai/),
for research and evaluation only, and requests are logged by the provider.

Usage (from the project root):
    python experiments/decider/run_d3.py --limit 5                          # smoke test
    python experiments/decider/run_d3.py                                    # d3-ultra, all messages
    python experiments/decider/run_d3.py --model vllm-sr/d3-flash          # the 9B model
    python experiments/decider/compare_deciders.py report \
        --pred clef=experiments/decider/inputs/clef_job.log \
        --pred d3u=experiments/decider/inputs/d3u_predictions.csv

Output: experiments/decider/inputs/<prefix>_predictions.csv (git-ignored), prefix d3u (ultra) or d3f (flash),
columns <prefix>_label, _conf, _emergency, _has::<condition>, _ms (network round trip, 7 questions), _tokens.
"""

import argparse
import asyncio
import json
import os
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

URL = "https://app.vllm-sr.ai/v1/systemone"
PREFIXES = {"vllm-sr/d3-ultra": "d3u", "vllm-sr/d3-flash": "d3f"}
RETRY_STATUS = (429, 500, 502, 503, 504)


async def score(texts: pd.DataFrame, key: str, model: str, prefix: str, concurrency: int) -> pd.DataFrame:
    questions = build_systemone_questions()
    semaphore = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=60, headers=headers) as client:

        async def ask(row_id: int, text: str) -> dict:
            body = {"model": model, "state": json.dumps({"owner_message": text}), "questions": questions}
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
            failed = [k for k, a in answers.items() if "error" in a]
            if failed:
                raise RuntimeError(f"row {row_id}: questions failed: {failed}: {answers[failed[0]]}")
            condition = answers["condition"]
            row = {
                "row_id": row_id,
                f"{prefix}_label": condition["choice"],
                f"{prefix}_conf": condition["probabilities"][condition["choice"]],
                f"{prefix}_emergency": answers["emergency"]["noul"],
                f"{prefix}_ms": ms,
                f"{prefix}_tokens": (data.get("usage") or {}).get("input_tokens"),
            }
            for c in CONDITIONS:
                row[f"{prefix}_has::{c}"] = answers[f"has::{c}"]["noul"]
            return row

        rows = await asyncio.gather(*(ask(r, t) for r, t in zip(texts["row_id"], texts["text"])))
    return pd.DataFrame(rows).sort_values("row_id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default=str(HERE / "inputs" / "texts.csv"))
    parser.add_argument("--model", default="vllm-sr/d3-ultra")
    parser.add_argument("--limit", type=int, help="score only the first N messages")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get("VLLM_SR_API_KEY")
    if not key:
        sys.exit("Missing VLLM_SR_API_KEY in .env (free key: https://app.vllm-sr.ai/)")

    prefix = PREFIXES.get(args.model, args.model.split("/")[-1].replace("-", "").lower())
    texts = pd.read_csv(args.inputs)
    if args.limit:
        texts = texts.head(args.limit)
    print(f"scoring {len(texts)} messages with {args.model} at {URL}")
    t0 = time.perf_counter()
    preds = asyncio.run(score(texts, key, args.model, prefix, args.concurrency))
    elapsed = time.perf_counter() - t0

    out = Path(args.inputs).with_name(f"{prefix}_predictions.csv")
    preds.to_csv(out, index=False)
    print(
        f"done in {elapsed:.0f} s: median latency {statistics.median(preds[f'{prefix}_ms']):.0f} ms (7 questions), "
        f"{int(preds[f'{prefix}_tokens'].sum()):,} input tokens"
    )
    print(f"predictions: {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
