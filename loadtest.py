"""Load test for any OpenAI-style /v1/completions server.

  burst : N users send one request at the same moment (E1, E2, E4)
  mixed : 7 long requests start, 1 short request arrives 1 s later (E3)

Writes results/<tag>_<scenario>.json
"""
import argparse, asyncio, json, os, statistics, time
import httpx

PROMPTS = [
    "Explain how a GPU runs a neural network, step by step.",
    "Write a short story about a robot learning to paint.",
    "What are the main causes of inflation in an economy?",
    "Describe the water cycle to a ten year old.",
    "Give me a plan to learn Python in thirty days.",
    "Why is the sky blue? Explain the physics.",
    "Summarise the history of the printing press.",
    "List tips for writing clean, readable code.",
]


async def send_request(client, url, model, prompt, max_tokens, t0):
    """Stream one completion; return its timings."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
            "stream": True, "ignore_eos": True, "temperature": 0}
    start, first = time.perf_counter(), None
    async with client.stream("POST", url, json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                if first is None and json.loads(line[6:])["choices"][0]["text"]:
                    first = time.perf_counter()
    end = time.perf_counter()
    return {"start": start - t0, "ttft": (first or end) - start, "latency": end - start,
            "tokens": max_tokens}


def percentile(xs, q):
    """Nearest-rank percentile, q in 0..1."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


async def run_burst(client, url, model, n, max_tokens):
    """N users send one request at the same moment."""
    t0 = time.perf_counter()
    rs = await asyncio.gather(*[send_request(client, url, model, PROMPTS[i % len(PROMPTS)], max_tokens, t0)
                                for i in range(n)])
    wall = time.perf_counter() - t0
    lat, ttft = [r["latency"] for r in rs], [r["ttft"] for r in rs]
    return {"users": n, "wall_s": wall, "throughput_tok_s": n * max_tokens / wall,
            "ttft_p50": percentile(ttft, .5), "ttft_p95": percentile(ttft, .95), "ttft_max": max(ttft),
            "latency_p50": percentile(lat, .5), "latency_p95": percentile(lat, .95), "latency_max": max(lat),
            "requests": rs}


VARIED = [64, 1024, 128, 512, 32, 256, 768, 96]  # answer lengths, cycled


async def run_varied(client, url, model, n, gap):
    """N users with very different answer lengths, arriving `gap` s apart."""
    t0 = time.perf_counter()
    async def one(i):
        await asyncio.sleep(i * gap)
        try:
            return await send_request(client, url, model, PROMPTS[i % len(PROMPTS)], VARIED[i % len(VARIED)], t0)
        except Exception as e:
            return {"error": repr(e)[:200], "start": i * gap}
    rs = await asyncio.gather(*[one(i) for i in range(n)])
    ok = [r for r in rs if "error" not in r]
    wall = time.perf_counter() - t0
    lat = [r["latency"] for r in ok] or [0]
    return {"users": n, "ok": len(ok), "failed": n - len(ok), "wall_s": wall,
            "throughput_tok_s": sum(r["tokens"] for r in ok) / wall,
            "latency_p50": percentile(lat, .5), "latency_max": max(lat), "requests": rs}


async def run_mixed(client, url, model, long_tokens, short_tokens, delay):
    """7 long requests, then one short request after `delay` seconds."""
    t0 = time.perf_counter()
    longs = [asyncio.create_task(send_request(client, url, model, PROMPTS[i], long_tokens, t0)) for i in range(7)]
    await asyncio.sleep(delay)
    short = await send_request(client, url, model, "What is 2 + 2?", short_tokens, t0)
    longs = await asyncio.gather(*longs)
    return {"short": short, "longs": longs, "long_tokens": long_tokens,
            "short_tokens": short_tokens, "short_arrives_s": delay}


async def main(a):
    url = a.url.rstrip("/") + "/v1/completions"
    os.makedirs("results", exist_ok=True)
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        await send_request(client, url, a.model, "warm up", 8, time.perf_counter())
        if a.scenario == "burst":
            res = []
            for n in a.users:
                r = await run_burst(client, url, a.model, n, a.max_tokens)
                print(f"{a.tag:>8} users={n:>3}  {r['throughput_tok_s']:7.1f} tok/s  "
                      f"TTFT p50 {r['ttft_p50']:6.2f}s  latency p50 {r['latency_p50']:6.2f}s "
                      f"max {r['latency_max']:6.2f}s", flush=True)
                res.append(r)
        elif a.scenario == "varied":
            res = []
            for n in a.users:
                async with httpx.AsyncClient() as c:
                    await c.post(a.url.rstrip("/") + "/reset_stats")
                r = await run_varied(client, url, a.model, n, a.gap)
                async with httpx.AsyncClient() as c:
                    try:
                        r["server"] = (await c.get(a.url.rstrip("/") + "/stats")).json()
                    except Exception:
                        r["server"] = None
                print(f"{a.tag:>8} varied users={n:>3}  ok {r['ok']:>3} failed {r['failed']:>3}  "
                      f"{r['throughput_tok_s']:7.1f} tok/s  latency p50 {r['latency_p50']:6.2f}s "
                      f"max {r['latency_max']:6.2f}s  server {r['server']}", flush=True)
                res.append(r)
                if r["failed"]:
                    break
        else:
            res = await run_mixed(client, url, a.model, a.long_tokens, a.short_tokens, a.delay)
            s = res["short"]
            print(f"{a.tag:>8} short request: TTFT {s['ttft']:.2f}s  done after {s['latency']:.2f}s "
                  f"(longs take {max(r['latency'] for r in res['longs']):.2f}s)")
    out = {"tag": a.tag, "scenario": a.scenario, "max_tokens": a.max_tokens, "results": res}
    with open(f"results/{a.tag}_{a.scenario}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--scenario", choices=["burst", "mixed", "varied"], default="burst")
    ap.add_argument("--users", type=lambda s: [int(x) for x in s.split(",")], default=[1, 4, 16, 32])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--long-tokens", type=int, default=512)
    ap.add_argument("--short-tokens", type=int, default=16)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--gap", type=float, default=0.05, help="varied: seconds between arrivals")
    asyncio.run(main(ap.parse_args()))
