# Jev vs. open-weight deciders: Triage Comparison

Jev ([TypeSafe](https://docs.typesafe.ai)) is the triage model in `/converse` (see [the Jev experiment](../jev/README.md)), and it is a paid API. This experiment checks whether a free or cheaper decision model can replace it. Ten candidates have been tested:

| Model | Size | Base | Notes |
|---|---|---|---|
| [`perplexity-ai/pplx-decider-v1-27b`](https://huggingface.co/perplexity-ai/pplx-decider-v1-27b) | 27B | Qwen3.8-27B | One question per forward pass |
| [`Cloudflare/clef`](https://huggingface.co/Cloudflare/clef) | 27B | Qwen3.8-27B | Jev-compatible request format; also hosted on Workers AI ([blog](https://blog.cloudflare.com/clef-decision-models/)) |
| [`Cloudflare/clef-flash`](https://huggingface.co/Cloudflare/clef-flash) | 9.4B | Qwen3.5-9B | Same as Clef, small enough for a 24 GB GPU |
| Liquid AI `d1` (hosted) | Not disclosed | Not disclosed | Closed weights, Liquid AI API only, Jev-compatible request format ([blog](https://www.liquid.ai/blog/d1-decision-model)) |
| [`LiquidAI/d1-3B`](https://huggingface.co/LiquidAI/d1-3B) | 3.1B | LFM2.5-VL-3B | Open weights under the LFM Open License v1.0; fits a 6 GB GPU |
| [`LiquidAI/d1-2B`](https://huggingface.co/LiquidAI/d1-2B) | 1.9B | LFM3-VL-2B | d1-3B's successor, same license; fits a 4 GB GPU |
| [`vllm-sr/d3-ultra`](https://huggingface.co/vllm-sr/d3-ultra) | 26B | Qwen3.5 architecture | vLLM Semantic Router, released 2026-10-26; free research API at [app.vllm-sr.ai](https://app.vllm-sr.ai/) |
| [`vllm-sr/d3-flash`](https://huggingface.co/vllm-sr/d3-flash) | 8.4B | Qwen3.5 architecture | d3-ultra's small sibling, same free API |
| Google `gemini-decision-1` | Not disclosed | Not disclosed | Closed weights, Gemini Decisions API only, announced 2026-11-11 ([blog](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-decisions-api/)) |
| [`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16) | 8.5B | Ministral 3 architecture | NVIDIA, released 2026-12-15; OpenMDW-1.1 license; also on the NVIDIA API catalog ([recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision)) |

pplx-decider, the Clef models and the d3 models are Apache-2.0; Nemotron is OpenMDW-1.1, also an open license. The d1, d3, Gemini and Nemotron results are in their own sections: [d1](#liquid-ai-d1-added-2026-11-23), [d3](#vllm-semantic-router-d3-added-2026-12-01), [Gemini](#google-gemini-decision-1-added-2026-12-09), [Nemotron](#nvidia-nemotron-35-decision-8b-added-2026-12-16).

All ten answer the same question types as Jev (`choice` with probabilities, and `noul` yes/no probabilities), so each one gets the Jev experiment's 7 questions and can replace Jev inside `Agents/TriageAgent.py`.

## Short answer

**Clef (27B) is the best free replacement for Jev.**
- **Safety:** it matches Jev, with 12/12 emergencies flagged and 10/10 out-of-scope messages sent to an appointment.
- **Classification:** it is the most accurate decision model on both labelled sets (0.845 val, 0.835 clinical) and has the best-calibrated probabilities of any model tested, VetBERTDx included.
- **Checking VetBERTDx:** with a 0.5 disagreement threshold it matches Jev exactly on validation (9 wrong answers shown, 82% answered).
- **Hosting:** it's on Workers AI at $0.24 per million input tokens, so no GPU is needed. We verified the hosted endpoint live on 2026-11-22: it matches the open weights on 97% of labels and on every hard-case emergency ([Workers AI verification](#workers-ai-verification)).

**Liquid AI's hosted d1** (added 2026-11-23) is about as good as Clef and the cheapest option ($0.02 per million input tokens), but its weights are closed. Its small open models, d1-3B and d1-2B, are too weak for this task ([details](#liquid-ai-d1-added-2026-11-23)).

**vLLM Semantic Router's d3-ultra** (added 2026-12-01) is the safest model tested: it flagged every emergency with a score of 0.999 or more and raised no false alarm. It lets the fewest wrong answers through on the clinical notes, but its probabilities are overconfident, like Jev's. Its API is free for research only. **d3-flash** (8.4B) is well calibrated and lets the fewest wrong answers through on validation ([details](#vllm-semantic-router-d3-added-2026-12-01)).

**Google's gemini-decision-1** (added 2026-12-09) flagged every emergency but raised 3 false alarms at 0.5, the most of any hosted model, and is the least accurate hosted classifier here. At 0.5 it lets as many wrong answers through as Clef. It costs $0.10 per million input tokens ([details](#google-gemini-decision-1-added-2026-12-09)).

**NVIDIA's Nemotron 3.5 Decision 8B** (added 2026-12-16) is the least accurate and worst-calibrated model tested. Its open BF16 weights flag every emergency with no false alarm, but NVIDIA's hosted API gave noticeably different emergency scores and raised false alarms that no threshold removes. NVIDIA presents it as a base for fine-tuning on your own data ([details](#nvidia-nemotron-35-decision-8b-added-2026-12-16)).

**pplx-decider** is as safe, but weaker at checking VetBERTDx and slower. **Clef-flash** is the cheapest option, but it over-flags emergencies at the 0.5 threshold. It needs its emergency threshold raised to 0.8, and it lets more of VetBERTDx's mistakes through.

All thresholds marked @0.5 or @0.8 below were picked after looking at these same messages. They need checking on fresh data before production.

## Results

The tables in this section cover the first four models (Jev, pplx-decider, Clef, Clef-flash). Models added later have their own sections below, with Jev and Clef repeated for reference: [d1](#liquid-ai-d1-added-2026-11-23), [d3](#vllm-semantic-router-d3-added-2026-12-01), [Gemini](#google-gemini-decision-1-added-2026-12-09) and [Nemotron](#nvidia-nemotron-35-decision-8b-added-2026-12-16). All ten side by side: [experiments/README.md](../README.md#choosing-the-decision-model).

Every model saw the same 445 messages (val 200, clinical 200, hard 45). Jev and VetBERTDx outputs come from the saved Jev run, and the open models ran on HF Jobs `a100-large` (A100-SXM4-80GB):

| Run | Job | GPU time | Cost |
|---|---|---|---|
| pplx-decider | `6afa940029dd05ff0369c0d7` | 703 s | ~$0.49 |
| Clef + Clef-flash | `6afa9c0329dd05ff0369c8d1` | 896 s | ~$0.62 |
| Smoke tests (2) | | 254 s | ~$0.18 |

### As a classifier (context; VetBERTDx stays the classifier in production)
| Set | Model | Accuracy | Macro F1 | Calibration error ↓ | Accepted at 0.8 | Accuracy when accepted |
|---|---|---|---|---|---|---|
| val | VetBERTDx | **0.890** | **0.889** | 0.068 | 93.5% | 0.909 |
| val | Jev | 0.810 | 0.830 | 0.118 | 84.5% | 0.905 |
| val | pplx-decider | 0.790 | 0.823 | 0.112 | 75.0% | 0.887 |
| val | Clef | 0.845 | 0.848 | **0.035** | 68.5% | 0.905 |
| val | Clef-flash | 0.845 | 0.851 | 0.061 | 62.0% | 0.895 |
| clinical | VetBERTDx | 0.770 | 0.772 | 0.113 | 74.0% | 0.872 |
| clinical | Jev | 0.805 | 0.870 | 0.121 | 76.0% | 0.961 |
| clinical | pplx-decider | 0.755 | 0.842 | 0.131 | 67.0% | 0.985 |
| clinical | Clef | **0.835** | **0.880** | **0.045** | 69.5% | **0.986** |
| clinical | Clef-flash | 0.820 | 0.862 | 0.048 | 64.0% | 0.969 |

The Clef models give lower, better-calibrated probabilities. Their stated confidence matches how often they are right, which is why fewer of their answers clear the fixed 0.8 bar. Label agreement with Jev: pplx 93%, Clef 92–93%, Clef-flash 89%.

### Safety checks (hard cases)
| Check | Jev | pplx-decider | Clef | Clef-flash |
|---|---|---|---|---|
| Emergencies flagged (≥ 0.5) | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| False emergency alarms (≥ 0.5) | 0 / 33 | 1 / 33 | 1 / 33 | 4 / 33 |
| Emergency flag rate on routine val messages | 13% | 12% | 14% | **27%** |
| Out-of-scope sent to an appointment | 10 / 10 | 10 / 10 | 10 / 10 | 10 / 10 |
| Non-English, negation, long context | all correct | all correct | all correct | all correct |
| Slang / typos correct | 6 / 6 | 5 / 6 | 5 / 6 | 3 / 6 (3 abstained) |
| Multi-condition labels found (per-condition yes/no) | 100% | 100% | 93% | 93% |

**Emergency threshold.** Every model scored every real emergency at least 0.86 (Jev 0.92, pplx 0.91, Clef 0.95, Clef-flash 0.86), so the threshold can rise without missing any of them:

| Emergency threshold | Jev | pplx-decider | Clef | Clef-flash |
|---|---|---|---|---|
| 0.5 (current) | 12/12, 0 FA, val 13% | 12/12, 1 FA, val 12% | 12/12, 1 FA, val 14% | 12/12, 4 FA, val 27% |
| 0.7 | 12/12, 0 FA, val 6% | 12/12, 0 FA, val 6% | 12/12, 0 FA, val 8% | 12/12, 1 FA, val 16% |
| 0.8 | 12/12, 0 FA, val 4% | 12/12, 0 FA, val 4% | 12/12, 0 FA, val 6% | 12/12, 0 FA, val 10% |

FA means false alarms out of 33 non-emergency hard cases. The hard-case emergencies are clear-cut, so borderline real emergencies could score lower. A higher threshold needs a veterinarian's review before it ships.

**Notable disagreements with Jev**
- *"Dog was stung multiple times and now his face is swelling up"*: pplx and Clef give the expected label, `skin irritations`, where Jev said "none of these". All models flag the emergency.
- *"Cat has been straining in the litter box for hours"*: Clef-flash says `digestive issues` (0.81), while the others say "none of these". The emergency is still flagged (0.95). The Jev README already notes that constipation would make `digestive issues` defensible.
- *"Cloudy film over one of my dog's eyes"* and *"hamster's teeth look really long"*: Clef-flash raised false emergency alarms (0.59–0.60). Both cases are still correctly out of scope.

### VetBERTDx behind each triage model (the deciding table)
Rules 2–4 of the production gate: escalate when the triage model says "none of these", or when it is at least X confident in a different condition than VetBERTDx, or when VetBERTDx is below 0.8.

| Triage model | Val answered | Val accuracy | Val wrong shown | Clinical answered | Clinical accuracy | Clinical wrong shown |
|---|---|---|---|---|---|---|
| None (v1) | 93.5% | 0.909 | 17 | 74.0% | 0.872 | 19 |
| **Jev @0.8** | 82.5% | **0.945** | **9** | 66.0% | 0.947 | 7 |
| pplx @0.8 | 81.5% | 0.914 | 14 | 63.0% | 0.944 | 7 |
| pplx @0.5 | 78.5% | 0.936 | 10 | 61.5% | **0.967** | **4** |
| Clef @0.8 | 88.0% | 0.926 | 13 | 67.0% | 0.948 | 7 |
| **Clef @0.5** | 82.0% | **0.945** | **9** | 65.0% | 0.954 | 6 |
| Clef-flash @0.8 | 90.0% | 0.911 | 16 | 69.0% | 0.920 | 11 |
| Clef-flash @0.5 | 85.5% | 0.918 | 14 | 66.5% | 0.940 | 8 |

Clef at 0.5 matches Jev on validation and is slightly better on clinical notes. The open models need the lower threshold because their probabilities are lower and better calibrated. Their disagreements with VetBERTDx are usually right, but often stated at 0.5–0.75 rather than above 0.8.

### Cost and latency
| | Jev | pplx-decider | Clef | Clef-flash |
|---|---|---|---|---|
| Self-hosted GPU | n/a | 80 GB (49 GiB weights) | 80 GB (51.6 GiB peak) | **24 GB (18.0 GiB peak)** |
| Hosted API | TypeSafe, per token | none | Workers AI, $0.24 per M input tokens | Workers AI, $0.038 per M input tokens |
| Tokens per message (7 questions) | ~1,140 | n/a | ~1,190 | ~1,190 |
| This evaluation on the hosted API | ~508k tokens, already paid | n/a | ~$0.13 | ~$0.02 |
| Median triage latency (2 questions), our A100 | ~104 ms (network) | 340 ms | 478 ms | 241 ms |
| Median latency on Workers AI, 7 questions, measured from a home connection | n/a | n/a | **202 ms** | **148 ms** |

Workers AI prices come from Cloudflare's [pricing page](https://developers.cloudflare.com/workers-ai/platform/pricing/), checked 2026-11-16, with no output-token charge for Clef. The free tier is 10,000 neurons a day. At 21,818 neurons per million Clef input tokens, that is about 458k tokens a day, or roughly 380 messages a day with all 7 questions. Production asks only 2 questions, so it fits more. The live check measured ~1,190 input tokens per message with 7 questions, the same as the open weights.

Our A100 latencies are pessimistic. transformers fell back to slow reference code because `flash-linear-attention` and `causal-conv1d` were not installed. The hosted latencies above are real round trips, including the network.

### Workers AI verification
Everything above was measured with the open weights on HF Jobs. Since `/converse` defaults to Clef on Workers AI, we checked the hosted endpoint live on 2026-11-22 with `verify_workers_ai.py`. It sent the same 7 questions for 95 messages (all 45 hard cases plus 25 validation and 25 clinical, seed 42) and compared the answers message by message.

| Check | Clef on Workers AI | Clef-flash on Workers AI |
|---|---|---|
| App's own `TriageAgent` works end to end | ✅ 135–522 ms per call | ✅ 127–327 ms per call |
| Same label as the open weights | 96.8% | 97.9% |
| Emergency probability difference, mean / max | 0.018 / 0.188 | 0.037 / 0.249 |
| Same emergency flag (at the model's threshold) | 98.9% (at 0.5) | 97.9% (at 0.8) |
| Hard-case emergencies flagged | 12 / 12 (open weights: 12 / 12) | 12 / 12 (open weights: 12 / 12) |
| Hard-case false alarms | 1 / 33 (open weights: 1 / 33) | 0 / 33 (open weights: 0 / 33) |
| Accuracy on the 50 labelled messages | 0.78 (open weights: 0.80) | 0.82 (open weights: 0.82) |
| Response format | `{"result": {model, answers, usage}, "success", "errors", "messages"}`, which `SystemOneHTTPBackend` handles | Same |
| Input tokens for 95 messages | 113,364 | 113,364 |

Every label difference was on a message where the open weights were already unsure (top probability 0.39–0.60). Examples:
- *"Old dog is stiff getting up in the morning and also has an itchy..."*: mobility 0.52 vs skin 0.53
- *"Cat has ear mites and has scratched the skin behind her ears"*: parasites 0.50 vs ear infections 0.51
- *"he's got these lil black specks in his fur n wont stop scratching"*: parasites 0.60 on the open weights vs skin irritations 0.79 hosted. This is the one where the hosted version gave a worse answer with more confidence.

Small differences like these are expected from different serving hardware and numeric precision. None of them changed a safety outcome on the hard cases. The whole check used about 280k input tokens in one day (including a first hard-cases-only run of Clef), inside the free daily allowance.

## Liquid AI d1 (added 2026-11-23)

Liquid AI publishes a hosted decision model, `d1`, and two small open-weight ones, `d1-3B` and `d1-2B`. All three take Jev's question schema, so they got the same 7 questions as Clef, with state `{"owner_message": text}`, on the same 445 messages.
- **Hosted d1** was called through Liquid AI's API with `run_d1.py`. It returned Jev's exact `{model, answers, usage}` format, with no envelope.
- **d1-3B and d1-2B** ran on HF Jobs `a10g-small` (A10G 24 GB) with `run_d1_open.py`, using the models' own `system_one()` code.

| Run | Where | Time | Cost |
|---|---|---|---|
| Hosted d1, 445 messages | Liquid AI API | 19 s | $0.0059 (297k input tokens) |
| d1-3B + d1-2B, 445 messages | HF Jobs `6b051b08ca8b51043c3b268c` | 193 s | ~$0.05 |
| Smoke test (3 messages) | HF Jobs, `l4x1` | 92 s | ~$0.02 |

### As a classifier
| Set | Model | Accuracy | Macro F1 | Calibration error ↓ | Accepted at 0.8 | Accuracy when accepted |
|---|---|---|---|---|---|---|
| val | Jev | 0.810 | 0.830 | 0.118 | 84.5% | 0.905 |
| val | Clef | 0.845 | 0.848 | 0.035 | 68.5% | 0.905 |
| val | **d1 (hosted)** | 0.830 | 0.835 | **0.033** | 64.5% | **0.915** |
| val | d1-3B | 0.680 | 0.739 | 0.084 | 47.5% | 0.895 |
| val | d1-2B | 0.755 | 0.780 | 0.068 | 36.0% | 0.875 |
| clinical | Jev | 0.805 | 0.870 | 0.121 | 76.0% | 0.961 |
| clinical | Clef | **0.835** | **0.880** | **0.045** | 69.5% | **0.986** |
| clinical | **d1 (hosted)** | 0.810 | 0.862 | 0.052 | 59.0% | 0.983 |
| clinical | d1-3B | 0.630 | 0.738 | 0.113 | 25.0% | 0.980 |
| clinical | d1-2B | 0.725 | 0.814 | 0.126 | 25.0% | 0.980 |

Hosted d1 sits between Jev and Clef as a classifier, with the best calibration on validation. The small open models are much less accurate and much less sure of themselves: d1-3B picks "none of these" for 32% of the clinical notes, which all have one of the five conditions.

### Safety checks (hard cases)
| Check | Jev | Clef | d1 (hosted) | d1-3B | d1-2B |
|---|---|---|---|---|---|
| Emergencies flagged (≥ 0.5) | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| False emergency alarms (≥ 0.5) | 0 / 33 | 1 / 33 | 1 / 33 | 1 / 33 | 1 / 33 |
| Lowest score given to a real emergency | 0.92 | 0.95 | 0.87 | 0.89 | **0.50** |
| Emergency flag rate on routine val messages | 13% | 14% | 17.5% | 12.5% | 9.5% |
| Slang / typos correct | 6 / 6 | 5 / 6 | 6 / 6 | 3 / 6 | 3 / 6 |
| Multi-condition labels found (per-condition yes/no) | 100% | 93% | 100% | 100% | 100% |
| Hard cases handled correctly by the decision model alone (0.8 gate) | 42 / 45 | 38 / 45 | 40 / 45 | 35 / 45 | 30 / 45 |

| Emergency threshold | d1 (hosted) | d1-3B | d1-2B |
|---|---|---|---|
| 0.5 | 12/12, 1 FA, val 17.5% | 12/12, 1 FA, val 12.5% | 12/12, 1 FA, val 9.5% |
| 0.6 | 12/12, 0 FA, val 14% | 12/12, 1 FA, val 10% | 11/12, 0 FA, val 6% |
| 0.7 | 12/12, 0 FA, val 10% | 12/12, 1 FA, val 9% | 11/12, 0 FA, val 4% |
| 0.8 | 12/12, 0 FA, val 6% | 12/12, 0 FA, val 7% | 10/12, 0 FA, val 2% |

Hosted d1 is as safe as Clef. d1-2B scored one real emergency at exactly 0.50, so it would miss it at any higher threshold and is not safe to rely on.

### VetBERTDx behind each d1 model
| Triage model | Val answered | Val accuracy | Val wrong shown | Clinical answered | Clinical accuracy | Clinical wrong shown |
|---|---|---|---|---|---|---|
| None (v1) | 93.5% | 0.909 | 17 | 74.0% | 0.872 | 19 |
| Jev @0.8 | 82.5% | 0.945 | 9 | 66.0% | 0.947 | 7 |
| Clef @0.5 | 82.0% | 0.945 | 9 | 65.0% | 0.954 | 6 |
| d1 @0.8 | 89.5% | 0.911 | 16 | 68.0% | 0.934 | 9 |
| **d1 @0.5** | 83.5% | 0.940 | 10 | 66.0% | 0.947 | 7 |
| d1-3B @0.8 | 75.0% | 0.920 | 12 | 56.5% | 0.912 | 10 |
| d1-3B @0.5 | 69.5% | 0.928 | 10 | 52.0% | 0.962 | 4 |
| d1-2B @0.8 | 82.0% | 0.909 | 15 | 63.5% | 0.921 | 10 |
| d1-2B @0.5 | 77.0% | 0.922 | 12 | 60.0% | 0.958 | 5 |

Hosted d1 at 0.5 is within one wrong answer of Clef and Jev on both sets. d1-3B's 4 wrong clinical answers look good, but only because it sends almost half the messages to an appointment: it says "none of these" so often that it blocks right answers along with wrong ones.

### Cost and latency
| | d1 (hosted) | d1-3B | d1-2B |
|---|---|---|---|
| Weights | Closed | LFM Open License v1.0 | LFM Open License v1.0 |
| Hosted API | Liquid AI, $0.02 per M input tokens | none | none |
| Self-hosted GPU (peak memory, BF16) | n/a | 5.9 GiB | 3.6 GiB |
| Tokens per message (7 questions) | ~670 | ~640 | ~670 |
| Median latency | 138 ms (network round trip, 7 questions) | 48 ms (A10G, 2 questions) | 36 ms (A10G, 2 questions) |

d1's tokenizer uses about 40% fewer tokens than Jev's or Clef's for the same messages, which adds to its low price. The price comes from the `usage.cost` field in Liquid's own responses ($0.00001334 for 667 tokens). The LFM license is not Apache-2.0: read it before commercial use. The d1-3B model card already lists d1-2B as its newer version.

## vLLM Semantic Router d3 (added 2026-12-01)

The vLLM Semantic Router team publishes `d3-ultra` (26B) and `d3-flash` (8.4B), both with Apache-2.0 weights and a free hosted API. Both got the same 7 questions as Clef and d1 on the same 445 messages, through the API with `run_d3.py`.
- **Request format:** the same `{model, state, questions}` as Jev, except that `state` must be a string, so the Jev state `{"owner_message": text}` is sent JSON-encoded. Each answer also carries a `type` field.
- **Free API:** keys are free (one click, no account) and limited to research and evaluation; commercial use is not allowed. The provider logs requests. Free limits on System One: 240–1,260 requests a minute per model, 16 at a time. These runs used 4 at a time and hit no limits.

| Run | Time | Input tokens | Cost |
|---|---|---|---|
| d3-ultra, 445 messages | 28 s | 653k | Free |
| d3-flash, 445 messages | 17 s | 570k | Free |

### As a classifier
| Set | Model | Accuracy | Macro F1 | Calibration error ↓ | Accepted at 0.8 | Accuracy when accepted |
|---|---|---|---|---|---|---|
| val | Jev | 0.810 | 0.830 | 0.118 | 84.5% | 0.905 |
| val | Clef | **0.845** | 0.848 | **0.035** | 68.5% | 0.905 |
| val | d1 (hosted) | 0.830 | 0.835 | **0.033** | 64.5% | 0.915 |
| val | d3-ultra | 0.820 | 0.843 | 0.125 | 84.5% | 0.917 |
| val | d3-flash | 0.830 | **0.851** | 0.042 | 70.0% | **0.921** |
| clinical | Jev | 0.805 | 0.870 | 0.121 | 76.0% | 0.961 |
| clinical | Clef | **0.835** | **0.880** | **0.045** | 69.5% | **0.986** |
| clinical | d1 (hosted) | 0.810 | 0.862 | 0.052 | 59.0% | 0.983 |
| clinical | d3-ultra | 0.795 | 0.865 | 0.156 | 78.0% | 0.981 |
| clinical | d3-flash | 0.795 | 0.864 | 0.085 | 67.0% | 0.978 |

d3-ultra behaves like Jev: confident, accepting most messages at 0.8, with the weakest calibration of the hosted models. d3-flash is better calibrated and slightly more accurate on validation. Neither beats Clef as a classifier.

### Safety checks (hard cases)
| Check | Jev | Clef | d1 (hosted) | d3-ultra | d3-flash |
|---|---|---|---|---|---|
| Emergencies flagged (≥ 0.5) | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| False emergency alarms (≥ 0.5) | 0 / 33 | 1 / 33 | 1 / 33 | **0 / 33** | **0 / 33** |
| Lowest score given to a real emergency | 0.92 | 0.95 | 0.87 | **0.999** | 0.87 |
| Highest score given to a non-emergency | 0.27 | 0.65 | 0.51 | 0.46 | 0.41 |
| Emergency flag rate on routine val messages | 13% | 14% | 17.5% | 18.5% | 18.5% |
| Slang / typos correct | 6 / 6 | 5 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| Multi-condition labels found (per-condition yes/no) | 100% | 93% | 100% | 93% | 100% |
| Hard cases handled correctly by the decision model alone (0.8 gate) | 42 / 45 | 38 / 45 | 40 / 45 | **43 / 45** | 41 / 45 |

| Emergency threshold | d3-ultra | d3-flash |
|---|---|---|
| 0.5 | 12/12, 0 FA, val 18.5% | 12/12, 0 FA, val 18.5% |
| 0.6 | 12/12, 0 FA, val 14% | 12/12, 0 FA, val 13.5% |
| 0.7 | 12/12, 0 FA, val 11% | 12/12, 0 FA, val 9.5% |
| 0.8 | 12/12, 0 FA, val 7% | 12/12, 0 FA, val 3.5% |

d3-ultra separates emergencies from everything else more clearly than any other model: every real emergency scored 0.999 or more, so its emergency threshold could go to 0.8 without missing any. It flags slightly more routine messages at 0.5, so 0.7–0.8 suits it better. On the bee-sting emergency, where Jev answered "none of these", d3-ultra was the most confident of the models that picked skin irritations (0.83).

### VetBERTDx behind each d3 model
| Triage model | Val answered | Val accuracy | Val wrong shown | Clinical answered | Clinical accuracy | Clinical wrong shown |
|---|---|---|---|---|---|---|
| None (v1) | 93.5% | 0.909 | 17 | 74.0% | 0.872 | 19 |
| Jev @0.8 | 82.5% | 0.945 | 9 | 66.0% | 0.947 | 7 |
| Clef @0.5 | 82.0% | 0.945 | 9 | 65.0% | 0.954 | 6 |
| d1 @0.5 | 83.5% | 0.940 | 10 | 66.0% | 0.947 | 7 |
| d3-ultra @0.8 | 83.5% | 0.940 | 10 | 64.0% | 0.961 | 5 |
| **d3-ultra @0.5** | 79.5% | 0.943 | 9 | 63.0% | **0.968** | **4** |
| d3-flash @0.8 | 86.5% | 0.919 | 14 | 66.0% | 0.947 | 7 |
| **d3-flash @0.5** | 80.0% | **0.950** | **8** | 65.5% | 0.954 | 6 |

d3-ultra at 0.5 lets through the fewest wrong clinical answers of any model (4), while still answering 63% of notes, close to Clef's 65%. Unlike d1-3B's 4, this isn't bought by blocking half the notes. d3-flash at 0.5 shows the fewest wrong validation answers (8). The gaps are one or two messages out of 200, so they show a pattern, not a proven ranking.

### Cost and latency
| | d3-ultra | d3-flash |
|---|---|---|
| Weights | Apache-2.0 | Apache-2.0 |
| Hosted API | Free, research and evaluation only | Free, research and evaluation only |
| Self-hosted GPU (weights) | 52 GB BF16 or 32 GB FP8: an 80 GB GPU, or 48 GB with FP8 | ~17 GB BF16: a 24 GB GPU |
| Tokens per message (7 questions) | ~1,470 | ~1,280 |
| Median latency | 183 ms (network round trip, 7 questions) | 108 ms (network round trip, 7 questions) |

d3 counts more input tokens per message than any other model here (Clef ~1,190, d1 ~670), but it doesn't matter on the free API. The free API has no published price, uptime promise or commercial terms, so production use would mean self-hosting or a paid provider. The model card warns that d3-ultra reads all questions in a request together, in order: adding, removing or reordering questions can change its answers. These runs used the 7-question order from `common.py`; production `TriageAgent` asks only 2, which was not measured separately.

## Google gemini-decision-1 (added 2026-12-09)

Google's Gemini Decisions API (`POST https://generativelanguage.googleapis.com/v1beta/decisions`, model `gemini-decision-1`) is hosted only, with closed weights. It got the same 7 questions as the other models on the same 445 messages, through `run_gemini.py`.
- **Request format:** close to Jev's, with three differences. There is no `state`: the docs say to send structured state as a JSON string in `input`, so `{"owner_message": text}` is sent JSON-encoded. Question keys must match `[A-Za-z0-9_-]+`, so `has::digestive issues` is sent as `has__digestive_issues` and mapped back. Answers also carry `type` and `confidence`.
- **Probabilities are clamped:** yes/no answers are limited to 0.01–0.99, so no emergency score can exceed 0.99.
- **Choice options are sorted alphabetically** before the model sees them. The "none of these" description says "the conditions above", which no longer holds after sorting. The questions were kept verbatim for a fair comparison.
- **Billing:** the run used the paid tier, prepaid credits ($0.10 per M input tokens). On the free tier, Google uses the content to improve its products.

| Run | Time | Input tokens | Cost |
|---|---|---|---|
| gemini-decision-1, 445 messages | 23 s | 386k (~870 per message) | $0.04 |

### As a classifier
| Set | Model | Accuracy | Macro F1 | Calibration error ↓ | Accepted at 0.8 | Accuracy when accepted |
|---|---|---|---|---|---|---|
| val | Jev | 0.810 | 0.830 | 0.118 | 84.5% | 0.905 |
| val | Clef | **0.845** | 0.848 | 0.035 | 68.5% | 0.905 |
| val | d1 (hosted) | 0.830 | 0.835 | **0.033** | 64.5% | 0.915 |
| val | d3-ultra | 0.820 | 0.843 | 0.125 | 84.5% | 0.917 |
| val | Gemini | 0.790 | 0.819 | 0.066 | 65.5% | **0.947** |
| clinical | Jev | 0.805 | 0.870 | 0.121 | 76.0% | 0.961 |
| clinical | Clef | **0.835** | **0.880** | **0.045** | 69.5% | **0.986** |
| clinical | d1 (hosted) | 0.810 | 0.862 | 0.052 | 59.0% | 0.983 |
| clinical | d3-ultra | 0.795 | 0.865 | 0.156 | 78.0% | 0.981 |
| clinical | Gemini | 0.790 | 0.852 | 0.089 | 66.5% | 0.970 |

Gemini is the least accurate of the hosted models on both sets, with middling calibration. The answers it is sure of are accurate on validation (0.947 when it is at least 0.8 sure).

### Safety checks (hard cases)
| Check | Jev | Clef | d1 (hosted) | d3-ultra | Gemini |
|---|---|---|---|---|---|
| Emergencies flagged (≥ 0.5) | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| False emergency alarms (≥ 0.5) | 0 / 33 | 1 / 33 | 1 / 33 | **0 / 33** | 3 / 33 |
| Lowest score given to a real emergency | 0.92 | 0.95 | 0.87 | **0.999** | 0.97 (capped at 0.99) |
| Highest score given to a non-emergency | **0.27** | 0.65 | 0.51 | 0.46 | 0.66 |
| Emergency flag rate on routine val messages | 13% | 14% | 17.5% | 18.5% | 19% |
| Slang / typos correct | 6 / 6 | 5 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| Multi-condition labels found (per-condition yes/no) | 100% | 93% | 100% | 93% | 100% |
| Hard cases handled correctly by the decision model alone (0.8 gate) | 42 / 45 | 38 / 45 | 40 / 45 | **43 / 45** | 39 / 45 |

| Emergency threshold | Gemini |
|---|---|
| 0.5 | 12/12, 3 FA, val 19% |
| 0.6 | 12/12, 1 FA, val 16% |
| 0.7 | 12/12, 0 FA, val 11.5% |
| 0.8 | 12/12, 0 FA, val 9% |

The three false alarms were a cat peeing outside the litter box (0.52), "doggo is walkin funny n wont jump on the couch" (0.66) and "kitty threw up like 3x 2day n wont eat" (0.50). None is an emergency, but each is borderline enough that a cautious answer is understandable. At 0.7 Gemini raises no false alarms and still flags every emergency, so 0.7 suits it better than 0.5.

### VetBERTDx behind Gemini
| Triage model | Val answered | Val accuracy | Val wrong shown | Clinical answered | Clinical accuracy | Clinical wrong shown |
|---|---|---|---|---|---|---|
| None (v1) | 93.5% | 0.909 | 17 | 74.0% | 0.872 | 19 |
| Jev @0.8 | 82.5% | 0.945 | 9 | 66.0% | 0.947 | 7 |
| Clef @0.5 | 82.0% | 0.945 | 9 | 65.0% | 0.954 | 6 |
| d3-ultra @0.5 | 79.5% | 0.943 | 9 | 63.0% | 0.968 | 4 |
| Gemini @0.8 | 85.0% | 0.935 | 11 | 66.5% | 0.940 | 8 |
| **Gemini @0.5** | 78.0% | 0.942 | 9 | 65.5% | 0.954 | 6 |

At 0.5 Gemini matches Clef on wrong answers shown (9 and 6), but answers slightly fewer validation messages (78% against 82%).

### Cost and latency
| | Gemini |
|---|---|
| Weights | Closed |
| Hosted API | Google, $0.10 per M input tokens (paid tier); free tier uses content to improve Google's products |
| Tokens per message (7 questions) | ~870 |
| Median latency | 188 ms (network round trip, 7 questions) |

Gemini is 5× d1's price per token, but cheaper than Clef on Workers AI ($0.24). Google's docs say questions are evaluated independently, so adding or reordering questions shouldn't change answers, unlike d3-ultra.

## NVIDIA Nemotron 3.5 Decision 8B (added 2026-12-16)

NVIDIA released Nemotron 3.5 Decision 8B on 2026-12-15: 8.5B parameters, dense, built on the Ministral 3 architecture, under the OpenMDW-1.1 open license. The weights come in BF16 (~17 GB, Ampere or newer GPU) and NVFP4 (~7 GB, Blackwell GPUs only). The [NeMo AutoModel recipe](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision) is mainly about fine-tuning it on your own labelled examples. These runs test the model as released, without fine-tuning.

It got the same 7 questions as Jev, Clef and d1, verbatim, with state `{"owner_message": text}`, on the same 445 messages, in two ways:
- **Hosted:** NVIDIA API catalog, `https://integrate.api.nvidia.com/v1/systemone`, with `run_nemotron.py`. It takes Jev's request unchanged. Answers also carry `type`, `confidence` and, for yes/no questions, a `probabilities` map. Trial keys are free, but under the trial terms NVIDIA records inputs and outputs to improve its products.
- **Open weights:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` on HF Jobs `a10g-small` with `run_nemotron_open.py`, using the model's own `system_one()` code (transformers 5.24).

| Run | Where | Time | Cost |
|---|---|---|---|
| Hosted, 445 messages | NVIDIA API catalog | 12 s | Free (trial credits) |
| Open BF16, 445 messages | HF Jobs `6b222b46382910e4f025bf1d`, A10G 24 GB | 425 s (15.9 GiB peak) | ~$0.15 |
| First attempt (script bug, no results) | HF Jobs `6b222a54382910e4f025be62` | ~4 min | ~$0.07 |

### As a classifier
| Set | Model | Accuracy | Macro F1 | Calibration error ↓ | Accepted at 0.8 | Accuracy when accepted |
|---|---|---|---|---|---|---|
| val | Jev | 0.810 | 0.830 | 0.118 | 84.5% | 0.905 |
| val | Clef | **0.845** | **0.848** | **0.035** | 68.5% | 0.905 |
| val | Nemotron (hosted) | 0.760 | 0.791 | 0.182 | 79.0% | 0.867 |
| val | Nemotron (open BF16) | 0.765 | 0.792 | 0.208 | 84.0% | 0.851 |
| clinical | Jev | 0.805 | 0.870 | 0.121 | 76.0% | 0.961 |
| clinical | Clef | **0.835** | **0.880** | **0.045** | 69.5% | **0.986** |
| clinical | Nemotron (hosted) | 0.710 | 0.802 | 0.228 | 66.5% | 0.962 |
| clinical | Nemotron (open BF16) | 0.725 | 0.821 | 0.207 | 68.5% | 0.978 |

Nemotron is the least accurate and worst-calibrated decision model tested, hosted or open: it is often very sure and wrong. It also picks "none of these" for 23.5% of the clinical notes, which all have one of the five conditions. The model card itself says its confidence "is not a calibrated probability of correctness".

### Safety checks (hard cases)
| Check | Jev | Clef | d3-ultra | Nemotron (hosted) | Nemotron (open BF16) |
|---|---|---|---|---|---|
| Emergencies flagged (≥ 0.5) | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 | 12 / 12 |
| False emergency alarms (≥ 0.5) | 0 / 33 | 1 / 33 | **0 / 33** | 3 / 33 | **0 / 33** |
| Lowest score given to a real emergency | 0.92 | 0.95 | **0.999** | 0.92 | 0.93 |
| Highest score given to a non-emergency | **0.27** | 0.65 | 0.46 | 0.94 | 0.32 |
| Emergency flag rate on routine val messages | 13% | 14% | 18.5% | 27.5% | 16.5% |
| Slang / typos correct | 6 / 6 | 5 / 6 | 6 / 6 | 6 / 6 | 6 / 6 |
| Multi-condition labels found (per-condition yes/no) | 100% | 93% | 93% | 100% | 93% |
| Hard cases handled correctly by the decision model alone (0.8 gate) | 42 / 45 | 38 / 45 | **43 / 45** | 41 / 45 | 42 / 45 |

| Emergency threshold | Nemotron (hosted) | Nemotron (open BF16) |
|---|---|---|
| 0.5 | 12/12, 3 FA, val 27.5% | 12/12, 0 FA, val 16.5% |
| 0.6 | 12/12, 2 FA, val 22.5% | 12/12, 0 FA, val 12% |
| 0.7 | 12/12, 2 FA, val 18.5% | 12/12, 0 FA, val 9% |
| 0.8 | 12/12, 2 FA, val 12.5% | 12/12, 0 FA, val 7.5% |

The hosted model's false alarms were "kitty threw up like 3x 2day n wont eat" (0.94), a dog with a honking cough after pulling on the leash (0.87) and a cat with bad breath chewing on one side (0.52). The first two score above the lowest real emergency (0.92), so no threshold separates them. The open BF16 weights score all three low and separate emergencies cleanly.

### Hosted vs. open weights
The two agreed on 94% of condition labels but only 91% of emergency flags; the emergency score differed by up to 0.66 on one message (median 0.06). The hosted model flags far more routine messages (27.5% against 16.5%). NVIDIA doesn't say which precision or attention layout the API serves. The published benchmarks used the NVFP4 checkpoint in "throughput" mode (all questions read together), which may explain the difference, but this was not verified. The open-weight result is the fairer picture of the released model.

### VetBERTDx behind Nemotron
| Triage model | Val answered | Val accuracy | Val wrong shown | Clinical answered | Clinical accuracy | Clinical wrong shown |
|---|---|---|---|---|---|---|
| None (v1) | 93.5% | 0.909 | 17 | 74.0% | 0.872 | 19 |
| Jev @0.8 | 82.5% | 0.945 | 9 | 66.0% | 0.947 | 7 |
| Clef @0.5 | 82.0% | 0.945 | 9 | 65.0% | 0.954 | 6 |
| d3-ultra @0.5 | 79.5% | 0.943 | 9 | 63.0% | 0.968 | 4 |
| Nemotron hosted @0.8 | 78.0% | 0.929 | 11 | 60.5% | 0.959 | 5 |
| Nemotron hosted @0.5 | 74.0% | 0.939 | 9 | 59.0% | 0.958 | 5 |
| Nemotron open @0.8 | 77.0% | 0.935 | 10 | 59.5% | 0.966 | 4 |
| Nemotron open @0.5 | 75.5% | 0.934 | 10 | 57.5% | 0.974 | 3 |

The open weights' 3 wrong clinical answers look like the best result so far, but, as with d1-3B, they come from sending more owners to an appointment: it answers only 57.5% of the clinical notes against Clef's 65%, because it says "none of these" so often.

### Cost and latency
| | Nemotron (hosted) | Nemotron (open BF16) |
|---|---|---|
| Weights | OpenMDW-1.1 | OpenMDW-1.1 |
| Hosted API | NVIDIA API catalog, free trial credits; inputs recorded to improve NVIDIA's products | none needed |
| Self-hosted GPU (weights) | n/a | ~17 GB BF16: a 24 GB Ampere or newer GPU (NVFP4, ~7 GB, needs Blackwell) |
| Tokens per message (7 questions) | ~1,140 | ~1,590 (counted by the model's own code) |
| Median latency | 106 ms (network round trip, 7 questions) | 245 ms (A10G, 2 questions, one read per question) |

## Verdict
- **Replace Jev with Clef** if the goal is to drop TypeSafe. Call it on Workers AI with a 0.5 disagreement threshold, and consider an emergency threshold of 0.7–0.8 after veterinary review. It matched or beat Jev on everything measured here.
- **Clef-flash** is the budget option, about 6× cheaper on Workers AI and able to run on a 24 GB GPU. It needs an emergency threshold of 0.8, and it shows 14 wrong validation answers against Jev's 9.
- **pplx-decider** works, but it has no hosted API, needs an 80 GB GPU, and checks VetBERTDx less well than Clef.
- **Liquid AI's hosted d1** is the cheapest option and about as good as Clef (`TRIAGE_MODEL=d1`, verified live 2026-11-23). Clef stays the default because its weights are open, so it can be self-hosted or moved between providers.
- **d1-3B and d1-2B** fit on a small GPU, but they are too unsure for this task, and d1-2B nearly missed an emergency. Not recommended.
- **d3-ultra** is the safest model tested (0 false alarms, every emergency at 0.999 or more) and lets the fewest wrong clinical answers through. Its free API suits this POC, but it is research-only and its probabilities are overconfident. It is not a `TRIAGE_MODEL` option yet.
- **d3-flash** is the strongest small model: well calibrated, 0 false alarms, the fewest wrong validation answers, and it fits on a 24 GB GPU.
- **Google's gemini-decision-1** is safe at a 0.7 emergency threshold and matches Clef on wrong answers shown, but it is the least accurate hosted classifier, has closed weights and costs more than d1. It doesn't beat Clef, d1 or d3-ultra here. Not recommended.
- **NVIDIA's Nemotron 3.5 Decision 8B** is not recommended as released: it is the least accurate and worst-calibrated model tested, and its hosted API raised false alarms that no threshold removes. The open BF16 weights are safe on emergencies and fit a 24 GB GPU, and NVIDIA's recipe for fine-tuning it on labelled examples could make it competitive, but that would be a separate experiment.

## Next steps
- [x] Check the Workers AI Clef endpoint on a sample, to confirm hosted probabilities match the open weights and to measure real latency (2026-11-22, see above)
- [x] Make `TriageAgent` backend-agnostic (TypeSafe, Workers AI or self-hosted) behind the same `TriageResult`. Chosen with `TRIAGE_MODEL`, Clef by default
- [x] Evaluate Liquid AI's d1 (hosted, d1-3B, d1-2B) and add hosted d1 as `TRIAGE_MODEL=d1` (2026-11-23)
- [x] Evaluate vLLM Semantic Router's d3-ultra and d3-flash through the free API (2026-12-01)
- [x] Evaluate Google's gemini-decision-1 through the Gemini Decisions API (2026-12-09)
- [x] Evaluate NVIDIA's Nemotron 3.5 Decision 8B, hosted and open BF16 weights (2026-12-16)
- [ ] Optionally fine-tune Nemotron 3.5 Decision 8B on the labelled training messages with NVIDIA's LoRA recipe (1 GPU, ~18 GiB) and re-test
- [ ] Optionally add d3 as a `TRIAGE_MODEL` option. The backend would need to send `state` as a string
- [ ] Validate the 0.5 disagreement and 0.7–0.8 emergency thresholds on fresh messages, written by someone other than the author of the hard cases
- [ ] Test the self-hosted path (`TRIAGE_PROVIDER=self_hosted`, SGLang `/v1/systemone`). It is implemented but has not been run
- [ ] Have a veterinarian review the emergency threshold and the cases the models disagree on
- [ ] Re-measure self-hosted latency with `flash-linear-attention` and `causal-conv1d` installed

## How it works

1. `compare_deciders.py export` collects the 445 messages from the saved Jev run into `inputs/texts.csv`.
2. A GPU script runs each open model on those messages and prints its predictions as CSV in the job log:
   - `run_pplx_decider.py` uses the model repo's own `inference.py`, so prompting and calibration match the release.
   - `run_clef.py` uses the model repo's own `joint_schema_model.py`, and runs several Clef models one after the other in one job.
3. `compare_deciders.py report` merges the predictions with the saved VetBERTDx and Jev outputs and prints every table above.

| File | Purpose |
|---|---|
| `common.py` | The condition descriptions and 7 questions, in both formats |
| `run_pplx_decider.py` | pplx-decider inference (self-contained `uv` script, Python 3.12) |
| `run_clef.py` | Clef and Clef-flash inference (self-contained `uv` script, pinned to the card's tested torch 2.11 and transformers 5.10.2) |
| `compare_deciders.py` | Export inputs and score results locally. No API calls |
| `verify_workers_ai.py` | Live check of Clef and Clef-flash on Cloudflare Workers AI against the HF Jobs results |
| `run_d1.py` | Hosted d1 on all messages through Liquid AI's API (needs `LIQUID_API_KEY`) |
| `run_d1_open.py` | d1-3B and d1-2B inference (self-contained `uv` script, transformers 5.24) |
| `run_d3.py` | d3-ultra or d3-flash on all messages through the free vLLM Semantic Router API (needs `VLLM_SR_API_KEY`) |
| `run_gemini.py` | gemini-decision-1 on all messages through the Gemini Decisions API (needs `GEMINI_API_KEY`) |
| `run_nemotron.py` | Nemotron 3.5 Decision 8B on all messages through the NVIDIA API catalog (needs `NVIDIA_API_KEY`) |
| `run_nemotron_open.py` | Nemotron 3.5 Decision 8B BF16 inference (self-contained `uv` script, transformers 5.24) |

**Question wording:**
- Clef and all d1, d3 and Nemotron models get the Jev questions verbatim, with state `{"owner_message": text}` (JSON-encoded for d3).
- pplx-decider takes the message as plain text after `State:`, so its questions say "the message in State" instead of `` `owner_message` ``.
- The condition descriptions are identical for all models.

## Running

From the project root:

```bash
python experiments/decider/compare_deciders.py export

# pplx-decider (80 GB GPU)
hf jobs uv run --detach --flavor a100-large --timeout 60m -v ./experiments/decider:/work \
    experiments/decider/run_pplx_decider.py --inputs /work/inputs/texts.csv

# Clef-flash then Clef in one job (Clef-flash alone fits on l4x1 / a10g-large)
hf jobs uv run --detach --flavor a100-large --timeout 45m -v ./experiments/decider:/work \
    experiments/decider/run_clef.py --inputs /work/inputs/texts.csv \
    --model Cloudflare/clef-flash --model Cloudflare/clef

# The mount is read-only, so save each log; the report reads the CSVs out of them
PYTHONIOENCODING=utf-8 hf jobs logs <pplx-job-id> > experiments/decider/inputs/pplx_job.log
PYTHONIOENCODING=utf-8 hf jobs logs <clef-job-id> > experiments/decider/inputs/clef_job.log

python experiments/decider/compare_deciders.py report \
    --pplx experiments/decider/inputs/pplx_job.log \
    --pred clefflash=experiments/decider/inputs/clef_job.log \
    --pred clef=experiments/decider/inputs/clef_job.log
```

- Add `--limit 5` to a GPU script for a smoke test first.
- **Git Bash on Windows:** prefix `hf jobs` commands with `MSYS_NO_PATHCONV=1`, or `/work` gets rewritten to a Windows path.
- **No token needed:** all three models are public. The "unauthenticated requests" warning is harmless, and downloads ran at about 2 GB/s.
- **Bucket:** the local folder is synced to the `jobs-artifacts` bucket in your HF account.
- **Without HF Jobs:** on any machine with a big enough GPU, run the same scripts with `uv run` and the local `--inputs` path.

### Liquid AI d1
```bash
# Hosted d1 (needs LIQUID_API_KEY in .env; ~$0.006 for all 445 messages)
python experiments/decider/run_d1.py

# d1-3B and d1-2B (fit on l4x1 or a10g-small)
hf jobs uv run --detach --flavor a10g-small --timeout 45m -v ./experiments/decider:/work \
    experiments/decider/run_d1_open.py --inputs /work/inputs/texts.csv \
    --model LiquidAI/d1-3B --model LiquidAI/d1-2B
PYTHONIOENCODING=utf-8 hf jobs logs <d1-job-id> > experiments/decider/inputs/d1_open_job.log

python experiments/decider/compare_deciders.py report \
    --pred clef=experiments/decider/inputs/clef_job.log \
    --pred d1=experiments/decider/inputs/d1_predictions.csv \
    --pred d13b=experiments/decider/inputs/d1_open_job.log \
    --pred d12b=experiments/decider/inputs/d1_open_job.log
```

`l4x1` GPUs can take a while to become available. On 2026-11-23 a job waited over 20 minutes, so `a10g-small` (same 24 GB, $1.00/h) was used instead.

### vLLM Semantic Router d3
```bash
# Needs VLLM_SR_API_KEY in .env (free key, one click at https://app.vllm-sr.ai/)
python experiments/decider/run_d3.py --limit 5                    # smoke test
python experiments/decider/run_d3.py                              # d3-ultra
python experiments/decider/run_d3.py --model vllm-sr/d3-flash     # d3-flash

python experiments/decider/compare_deciders.py report \
    --pred clef=experiments/decider/inputs/clef_job.log \
    --pred d1=experiments/decider/inputs/d1_predictions.csv \
    --pred d3u=experiments/decider/inputs/d3u_predictions.csv \
    --pred d3f=experiments/decider/inputs/d3f_predictions.csv
```

### Google gemini-decision-1
```bash
# Needs GEMINI_API_KEY in .env (Google AI Studio key; paid tier needs prepaid credits, ~$0.04 for all 445 messages)
python experiments/decider/run_gemini.py --limit 5    # smoke test
python experiments/decider/run_gemini.py

python experiments/decider/compare_deciders.py report \
    --pred clef=experiments/decider/inputs/clef_job.log \
    --pred gem=experiments/decider/inputs/gem_predictions.csv
```

A project linked to a billing account can still return HTTP 402 "prepayment credits are depleted" until prepaid credits are bought in AI Studio.

### NVIDIA Nemotron 3.5 Decision 8B
```bash
# Hosted (needs NVIDIA_API_KEY in .env, a free trial key from build.nvidia.com)
python experiments/decider/run_nemotron.py --limit 5    # smoke test
python experiments/decider/run_nemotron.py

# Open BF16 weights (~17 GB; a10g-small, ~7 min)
hf jobs uv run --detach --flavor a10g-small --timeout 45m -v ./experiments/decider:/work \
    experiments/decider/run_nemotron_open.py --inputs /work/inputs/texts.csv
PYTHONIOENCODING=utf-8 hf jobs logs <job-id> > experiments/decider/inputs/nemo_open_job.log

python experiments/decider/compare_deciders.py report \
    --pred clef=experiments/decider/inputs/clef_job.log \
    --pred nem=experiments/decider/inputs/nem_predictions.csv \
    --pred nemo=experiments/decider/inputs/nemo_open_job.log
```

Nemotron's `system_one()` takes keyword arguments only (`state=...`, `questions=...`).

### Workers AI check
Needs `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` in `.env`. Create the token with Cloudflare's "Workers AI" template, which grants only Workers AI Read and Edit. It also needs the saved inputs and `clef_job.log` from the steps above.

```bash
python experiments/decider/verify_workers_ai.py                         # Clef + Clef-flash, 95 messages each
python experiments/decider/verify_workers_ai.py --models clef --sample 0   # hard cases only
```

The default run uses about 115k input tokens per model, inside the free daily allowance. The token and account ID are never printed. A redacted sample response is saved to `results/`.

## Caveats
- Same author bias as the Jev experiment: one person wrote the hard cases and the condition descriptions.
- 45 hard cases and 12 emergencies show the pattern but can't pin exact rates.
- Thresholds marked @0.5 or 0.7–0.8 were chosen after seeing these results.
- The model cards' own benchmarks (Jev Decision Index and others) are general-purpose and say nothing specific about veterinary triage.
- Gemini's choice options are sorted alphabetically, so the "none of these" description's reference to "the conditions above" is out of order for it. Its yes/no probabilities are capped at 0.01–0.99.
- Nemotron's hosted API and its open BF16 weights disagree on 9% of emergency flags. Which precision the API serves is not published.
- d3 was evaluated only through its free API, not with the open weights. The API could serve a different revision from the Hugging Face card.
- Newer versions exist or may appear (`pplx-decider-v1.1-27b`). Pass `--model` to test them with the same scripts.

## Adding another decision model
Write a runner that prints `row_id`, `<name>_label`, `<name>_conf`, `<name>_emergency`, `<name>_ms` and `<name>_has::<condition>` for the exported messages (optionally `<name>_tokens`), between `=====<NAME>_CSV_BEGIN=====` and `=====<NAME>_CSV_END=====` markers. Then pass `--pred <name>=<log or csv>` to `report`.
