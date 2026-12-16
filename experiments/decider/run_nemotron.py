"""
Score the 445 evaluation messages with NVIDIA's Nemotron 3.5 Decision 8B through the NVIDIA API catalog.

    nvidia/nemotron-3.5-decision-8b  (weights: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 and -NVFP4,
    8.5B dense, OpenMDW-1.1 license, released 2026-12-15)

The hosted endpoint https://integrate.api.nvidia.com/v1/systemone takes Jev's exact request,
{model, state, questions} with a dict state, and returns {model, answers, usage}. Answers also carry
`type`, `confidence` and, for yes/no questions, a `probabilities` map. So the 7 questions are the Jev
experiment's, verbatim (common.build_systemone_questions), with state {"owner_message": text}.

Needs NVIDIA_API_KEY (nvapi-...) in .env, never printed. Trial keys come from https://build.nvidia.com;
under the trial terms NVIDIA records inputs and outputs to improve its products, so send sample data only.

Usage (from the project root):
    python experiments/decider/run_nemotron.py --limit 5        # smoke test
    python experiments/decider/run_nemotron.py                  # all messages
    python experiments/decider/compare_deciders.py report \
        --pred clef=experiments/decider/inputs/clef_job.log \
        --pred nem=experiments/decider/inputs/nem_predictions.csv

Output: experiments/decider/inputs/nem_predictions.csv (git-ignored), columns nem_label, nem_conf, nem_emergency,
nem_has::<condition>, nem_ms (network round trip, 7 questions), nem_tokens.
"""

import argparse
import asyncio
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

URL = "https://integrate.api.nvidia.com/v1/systemone"
PREFIX = "nem"
RETRY_STATUS = (429, 500, 502, 503, 504)


def input_tokens(usage: dict):
    for field in ("input_tokens", "prompt_tokens", "total_input_tokens"):
        if usage.get(field) is not None:
            return usage[field]
    return None


async def score(texts: pd.DataFrame, key: str, model: str, concurrency: int) -> pd.DataFrame:
    questions = build_systemone_questions()
    semaphore = asyncio.Semaphore(concurrency)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=60, headers=headers) as client:

        async def ask(row_id: int, text: str) -> dict:
            body = {"model": model, "state": {"owner_message": text}, "questions": questions}
            async with semaphore:
                for attempt in range(7):
                    t0 = time.perf_counter()
                    try:
                        response = await client.post(URL, json=body)
                    except httpx.TransportError:
                        if attempt == 6:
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
                f"{PREFIX}_label": condition["choice"],
                f"{PREFIX}_conf": condition["probabilities"][condition["choice"]],
                f"{PREFIX}_emergency": answers["emergency"]["noul"],
                f"{PREFIX}_ms": ms,
                f"{PREFIX}_tokens": input_tokens(data.get("usage") or {}),
            }
            for c in CONDITIONS:
                row[f"{PREFIX}_has::{c}"] = answers[f"has::{c}"]["noul"]
            return row

        rows = await asyncio.gather(*(ask(r, t) for r, t in zip(texts["row_id"], texts["text"])))
    return pd.DataFrame(rows).sort_values("row_id")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default=str(HERE / "inputs" / "texts.csv"))
    parser.add_argument("--model", default="nvidia/nemotron-3.5-decision-8b")
    parser.add_argument("--limit", type=int, help="score only the first N messages")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        sys.exit("Missing NVIDIA_API_KEY in .env (trial key: https://build.nvidia.com)")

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
        f"{int(tokens.sum()):,} input tokens"
    )
    print(f"predictions: {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
