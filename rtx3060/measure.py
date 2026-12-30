"""Single and batched requests against a local vLLM OpenAI endpoint."""

import argparse
import http.client
import json
import math
import random
import statistics
import threading
import time
from concurrent import futures
from pathlib import Path

clock = time.perf_counter


def ms(t):
    return round(t * 1000, 3)


def pct(xs, p):
    return sorted(xs)[max(0, math.ceil(p * len(xs)) - 1)]


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--endpoint", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
ap.add_argument(
    "--cases",
    nargs="+",
    default=["256,128,1,5", "2048,128,1,3", "256,128,4,3", "256,128,16,3"],
)
ap.add_argument("--chat", action="store_true")
ap.add_argument("--warmups", type=int, default=2)
ap.add_argument(
    "--shared", type=int, default=0, help="Identical starting tokens on fixed requests"
)
a = ap.parse_args()
cfg = json.loads(a.endpoint.read_text())
headers = {"Authorization": "Bearer " + cfg["key"], "Content-Type": "application/json"}


def stream(index, prompt, gen, barrier, natural):
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=150)
    conn.connect()
    body = {
        "model": "bench",
        "temperature": 0.0,
        "max_tokens": gen,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    if natural:
        body.update(
            messages=[
                {
                    "role": "user",
                    "content": natural
                    if isinstance(natural, str)
                    else "Write a Python function clamp(value, low, high) that returns value limited to the inclusive range [low, high]. Include two assert examples. Output Python code only.",
                }
            ]
        )
    else:
        prng = random.Random(920742 + index)
        assert 0 <= a.shared < prompt
        fixed = random.Random(120742)
        ids = [fixed.randrange(1024, 12000) for _ in range(a.shared)]
        ids.extend(prng.randrange(1024, 12000) for _ in range(prompt - a.shared))
        body.update(prompt=ids, ignore_eos=True)
    raw = json.dumps(body).encode()
    barrier.wait(timeout=30)
    start = clock()
    tt0 = None
    last = None
    usage = None
    seen = 0
    first_count = 0
    chunks = []
    content = []
    try:
        conn.request(
            "POST",
            "/v1/" + ("chat/" if natural else "") + "completions",
            body=raw,
            headers=headers,
        )
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError((res.status, res.read()[:460]))
        done = False
        while line := res.readline():
            if not line.startswith(b"data:"):
                continue
            now = clock()
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            ev = json.loads(value)
            if "error" in ev:
                raise RuntimeError(str(ev["error"])[:500])
            u = ev.get("usage")
            if u:
                usage = u
            seen2 = (u or {}).get("completion_tokens") or 0
            choices = ev.get("choices") or []
            if seen2 > seen:
                if not tt0:
                    tt0, first_count = now, seen2
                chunks.append([ms(now - start), seen2])
                seen = seen2
                last = now
            if natural and choices:
                value = (choices[0].get("delta") or {}).get("content")
                if value:
                    content.append(value)
        end = clock()
        assert done and usage and tt0 and last > tt0 and seen > first_count, (
            done,
            usage,
            seen,
            first_count,
        )
        if not natural:
            assert (usage["prompt_tokens"], usage["completion_tokens"]) == (
                prompt,
                gen,
            ), usage
        result = {
            "i": index,
            "start": start,
            "end": end,
            "prompt": usage["prompt_tokens"],
            "generated": seen,
            "first_n": first_count,
            "ttft_ms": ms(tt0 - start),
            "e2e_ms": ms(end - start),
            "decode_tps": (seen - first_count) / (last - tt0),
            "chunks": chunks,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        }
        if natural:
            result["reply"] = "".join(content)
        return result
    finally:
        conn.close()


index = 0


def run(pg, gen, n, natural=False, warmup=False):
    global index
    barrier = threading.Barrier(n)
    with futures.ThreadPoolExecutor(n) as pool:
        tasks = [
            pool.submit(stream, index + i, pg, gen, barrier, natural) for i in range(n)
        ]
        results = [r.result() for r in tasks]
        index += n
    duration = max(r["end"] for r in results) - min(r["start"] for r in results)
    stats = {
        "kind": "chat" if natural else "fixed",
        "warmup": warmup,
        "shared": a.shared,
        "width": n,
        "prompt": results[0]["prompt"],
        "gen": results[0]["generated"],
        "ttft_ms": statistics.median(r["ttft_ms"] for r in results),
        "e2e_ms": statistics.median(r["e2e_ms"] for r in results),
        "decode_tps": round(statistics.median(r["decode_tps"] for r in results), 3),
        "output_tps": round(sum(r["generated"] for r in results) / duration, 3),
        "wall_ms": ms(duration),
    }
    if isinstance(natural, str):
        stats["task"] = natural
    print(json.dumps({k: v for k, v in stats.items() if k != "task"}), flush=True)
    with a.output.open("a") as out:
        out.write(json.dumps(stats | {"requests": results}) + "\n")
    return results


if __name__ == "__main__":
    for case in a.cases:
        pg, ng, n, repeat = map(int, case.split(","))
        for _ in range(a.warmups):
            run(pg, min(ng, 32), n, warmup=True)
        for _ in range(repeat):
            run(pg, ng, n)
    if a.chat:
        run(0, 128, 1, natural=True)
