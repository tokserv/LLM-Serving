# LLM-Serving

An LLM inference server built from scratch in five stages, each one fixing the bottleneck the previous stage exposed. Every stage is load-tested on a 6 GB RTX 4050 laptop GPU with Qwen3-1.7B (BF16), and compared against vLLM.

Based on the ideas in *Hands-On LLM Serving and Optimization* (Ch. 2–3). The serving code is plain PyTorch + Hugging Face Transformers; vLLM is used only as a benchmark to race against.

## Stages

`python server.py --stage N` serves an OpenAI-style `/v1/completions` endpoint (streaming supported).

| stage | what it adds | problem it fixes |
|---|---|---|
| 1 | one request at a time | baseline |
| 2 | static batching | users waiting in line |
| 3 | streaming | blank screen until the whole answer is done |
| 4 | continuous batching | short questions stuck behind long ones |
| 5 | paged KV cache (`paged.py`) | copying and padding the whole KV cache on every join/leave |

Stages 1–4 share one engine; only the scheduling rule changes. Stage 5 keeps the KV cache in a pool of fixed 16-token blocks, with its own forward pass and attention.

## Results (stages 1–4)

32 users at once, 128 tokens each:

| server | throughput | first token (median) | last user done |
|---|---|---|---|
| 1 sequential | 44 tok/s | 49.0 s | 92.3 s |
| 2 static batching | 748 tok/s | 5.47 s | 5.47 s |
| 3 + streaming | 734 tok/s | 0.12 s | 5.58 s |
| 4 continuous batching | 690 tok/s | 0.22 s | 5.93 s |
| vLLM | 1022 tok/s | 0.17 s | 4.00 s |

A short question ("What is 2 + 2?") arriving 1 s after 7 long 512-token jobs:

| server | short question done |
|---|---|
| 1 sequential | 82.0 s |
| 2 static batching | 17.4 s |
| 3 + streaming | 17.7 s |
| 4 continuous batching | 0.54 s |
| vLLM | 0.37 s |

## Files

| file | what it does |
|---|---|
| `server.py` | API server, workload manager (queue + admission), LLM engine, model loader |
| `paged.py` | stage 5 engine: block pool, block tables, paged attention |
| `loadtest.py` | `burst`, `mixed` and `varied` load scenarios against any `/v1/completions` server |
| `run_all.sh` | runs every stage plus vLLM, writes `results/` |
| `plot.py` | charts and `results/SUMMARY.md` from the load-test JSON |
| `test_engine.py` | checks the batched engines against a single-request forward pass |
| `kv_batching.ipynb` | Ch. 2 notebook: KV cache and batching |

## Run it

Needs an NVIDIA GPU and `torch`, `transformers`, `fastapi`, `uvicorn`, `httpx`, `matplotlib`.

```bash
python test_engine.py                 # correctness check for stages 2, 4, 5
python server.py --stage 4 &          # start one stage on :8000
python loadtest.py --tag stage4       # 1/4/16/32 users, 128 tokens each
python loadtest.py --tag stage4 --scenario mixed

./run_all.sh                          # all stages + vLLM, then charts
STAGES="4 5" ./run_all.sh             # only some stages
