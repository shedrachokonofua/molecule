# Skill selection benchmark, December 18, 2026

I labeled 24 direct requests, six changes of focus and eight requests that needed no skill. Each positive case has one preferred next skill. Some other skills could be useful. The [benchmark](../../scripts/bench-skill-routing.py) includes the prompts and expected labels. The [scores](2026-12-18-skill-routing-scores.csv) use the same zero-based variant numbers within each suite and label. The catalog was the 12 shared skills at dcf6d89.

| Method | First choice on direct tasks | First choice on changes | Median across 38 cases | p95 |
|---|---:|---:|---:|---:|
| BM25, in process | 14/24 | 1/6 | 0.077 ms | 0.14 ms |
| Aether Qwen3-VL-Reranker-8B | 23/24 | 3/6 | 305 ms | 397 ms |
| Gemini Decision 2 | 24/24 | 6/6 | 191 ms | 279 ms |

Requests ran serially from an M2 Max through Aether LiteLLM. Each request scored the whole catalog. Gemini answered 12 predicate questions. Qwen received the task as a query and the skills as documents. Adding a next-action instruction to the Qwen query after seeing its misses left all three misses unchanged. That exploratory variant only ran on the eight transition cases.

At a 0.5 cutoff for the single highest Gemini probability, all eight unrelated requests were skipped and all 30 intended first choices were retained. Qwen relevance scores have a different scale. Its highest score on an unrelated request exceeded its highest score on some relevant requests. A single cutoff cannot perfectly separate these examples. For both providers, validate thresholds on held-out trajectories before enabling automatic activation.

Gemini reported 70,539 input tokens over 38 requests. At [published pricing](https://aistudio.google.com/docs/pricing#gemini-decision-2) this costs about $0.0071. At 41,846 monthly requests with the same input length, that scales to $7.77 USD. Longer activity summaries, retries and main-model instruction costs are outside this estimate.

## Reproduction

Run from Molecule with the shared catalog checked out alongside it. The hosted variants read a single authorized LiteLLM key from standard input. The Gemini variant sends synthetic cases and catalog descriptions to Google.

```sh
uv run scripts/bench-skill-routing.py ../skills/skills bm25
uv run scripts/bench-skill-routing.py ../skills/skills qwen gemini
uv run scripts/bench-skill-routing.py ../skills/skills bm25 qwen gemini qwen-next --transitions
```

Treat these as smoke tests. They include short synthetic observations and no autonomous agent runs. The results measure selection and client latency. They do not establish that loaded instructions arrived in time or improved the resulting code.

## Mac comparison

The 30 basic cases also ran directly on the M2 Max with [Q8_0 weights](https://huggingface.co/GTrush/Qwen3-VL-Reranker-8B-Q8_0-GGUF-llama_cpp/tree/19daef660be4f8b4afacc91c7edf21744e2123e0) and llama.cpp b13435. The machine ranked 23/24 correctly at a median of 3.34 seconds and p95 of 3.59 seconds, excluding model loading. The local run did not include transitions. To repeat it, start llama-server with the downloaded text weights and run the local provider in another terminal.

```sh
llama-server --host 127.0.0.1 --port 38192 -m Qwen3-VL-Reranker-8B-Q8_0.gguf --reranking --pooling rank --ctx-size 8192 --batch-size 2048 --ubatch-size 2048 -ngl 99
uv run scripts/bench-skill-routing.py ../skills/skills local
```
