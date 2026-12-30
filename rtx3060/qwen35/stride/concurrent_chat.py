"""Measure whole blocks and individual streams on the same warm 4B server."""

import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Barrier

HERE = Path(__file__).resolve().parent


def plan(reverse=False):
    prompts = json.loads((HERE / "contrast.json").read_text())
    if len(prompts) != 24:
        raise ValueError("Expected 24 prompts")
    for j, order in enumerate(itertools.permutations((1, 2, 4))):
        cases = [
            {
                "index": i,
                "name": f"{prompts[i][0]}-{i + 1}",
                "prompt": prompts[i][1],
                "seed": 849200 + i,
            }
            for i in range(4 * j, 4 * j + 4)
        ]
        if sum(c["name"].startswith("code-") for c in cases) != 2:
            raise ValueError("Expected balanced block")
        for size in order[::-1] if reverse else order:
            yield j + 1, size, cases


def live(reverse=False):
    from messages import request
    from sample import counters
    from track import active, read_config, snapshot

    cfg, pid, engine, scope = read_config("look")
    name = "concurrentback" if reverse else "concurrent"

    def one(case, barrier):
        barrier.wait(timeout=10)
        turns = [{"role": "user", "content": case["prompt"]}]
        reply = request(cfg, turns, 0, case["seed"], 256)
        return {**case, **reply}

    with (
        (HERE / f"{name}.trace").open("x") as out,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        for block, size, cases in plan(reverse):
            if active(cfg):
                raise RuntimeError("Server occupied")
            before = counters(cfg)
            usage = snapshot(pid, engine, scope)
            rows = []
            start = time.perf_counter()
            for i in range(0, len(cases), size):
                barrier = Barrier(size)
                jobs = [pool.submit(one, c, barrier) for c in cases[i : i + size]]
                rows.extend(f.result() for f in jobs)
            end = time.perf_counter()
            diff = {k: v - usage[k] for k, v in snapshot(pid, engine, scope).items()}
            counts = {k: v - before[k] for k, v in counters(cfg).items()}
            d = {
                "block": block,
                "size": size,
                "start": start,
                "end": end,
                "rows": rows,
                "proc": diff,
                "counters": counts,
            }
            verify(d, block, size, cases)
            print(json.dumps(d, separators=(",", ":")), file=out, flush=True)
            print(
                block,
                size,
                round(sum(r["generated"] for r in rows) / (end - start), 2),
                "aggregate tok/s",
                flush=True,
            )


def verify(d, block, size, cases):
    c = d["counters"]
    if (
        d["block"] != block
        or d["size"] != size
        or c["request_prefill_time_seconds_count"] != 4
        or c["verified_tokens"] != c["draft_tokens"]
    ):
        raise ValueError("Incorrect workload or counters")
    if (
        c["draft_tokens"] <= 0
        or not 2 * c["drafts"] <= c["draft_tokens"] <= 4 * c["drafts"]
    ):
        raise ValueError("Unexpected draft count")
    if size == 1 and c["draft_tokens"] != 4 * c["drafts"]:
        raise ValueError("Unexpected single-request schedule")
    for item, case in zip(d["rows"], cases, strict=True):
        if not all(item[k] == case[k] for k in case):
            raise ValueError("Unexpected prompt")
        if (
            item["temperature"] != 0
            or item["limit"] != 256
            or item["cached"]
            or item["finish"] not in ("stop", "length")
        ):
            raise ValueError("Unexpected request")
        if not (
            item["reply"]
            and 0 < item["generated"] <= 256
            and item["generated"] == item["chunks"][-1][1]
            and d["start"] <= item["start"] < item["end"] <= d["end"]
            and 0 < item["visible_ms"] <= item["e2e_ms"]
            and abs(item["e2e_ms"] - (item["end"] - item["start"]) * 1000) < 0.01
        ):
            raise ValueError("Unexpected result")
    previous = d["start"]
    for i in range(0, 4, size):
        group = d["rows"][i : i + size]
        if min(r["start"] for r in group) < previous or max(
            r["start"] for r in group
        ) >= min(r["end"] for r in group):
            raise ValueError("Invalid request overlap")
        previous = max(r["end"] for r in group)


def summarize(data, reverse=False):
    previous = 0
    for row, (j, size, cases) in zip(data, plan(reverse), strict=True):
        verify(row, j, size, cases)
        if row["start"] < previous:
            raise ValueError("Overlapping groups")
        previous = row["end"]
    result = []
    baseline = {}
    for size in (1, 2, 4):
        blocks = [r for r in data if r["size"] == size]
        rows = [r for b in blocks for r in b["rows"]]
        if size == 1:
            baseline = {r["index"]: r for r in rows}
        tokens = sum(r["generated"] for r in rows)
        seconds = sum(b["end"] - b["start"] for b in blocks)
        ref_seconds = result[0]["wall_s"] if result else seconds
        result.append(
            {
                "clients": size,
                "requests": len(rows),
                "tokens": tokens,
                "wall_s": seconds,
                "factor": ref_seconds / seconds,
                "aggregate_tps": tokens / seconds,
                "median_user_tps": median(
                    1000 * r["generated"] / r["e2e_ms"] for r in rows
                ),
                "median_reply_ms": median(r["e2e_ms"] for r in rows),
                "median_text_ms": median(r["visible_ms"] for r in rows),
                "max_text_ms": max(r["visible_ms"] for r in rows),
                "max_pause_ms": max(
                    (
                        y - x
                        for r in rows
                        for x, y in itertools.pairwise(r["visible_chunks_ms"])
                    ),
                    default=0,
                ),
                "drafts_per_step": sum(b["counters"]["draft_tokens"] for b in blocks)
                / sum(b["counters"]["drafts"] for b in blocks),
                "stopped": sum(r["finish"] == "stop" for r in rows),
                "same": sum(
                    all(
                        r[k] == baseline[r["index"]][k]
                        for k in ("reply", "generated", "finish")
                    )
                    for r in rows
                ),
                "io_stall_s": sum(b["proc"]["io_stall_us"] for b in blocks) / 1e6,
            }
        )
    return result


def offline():
    from analyse import write

    results = []
    last = 0
    for n, tag in enumerate(("concurrent", "concurrentback")):
        path = HERE / "data" / (tag + ".trace")
        if n and not path.exists():
            continue
        data = list(map(json.loads, path.read_text().splitlines()))
        if data[0]["start"] < last:
            raise ValueError("Overlapping runs")
        last = data[-1]["end"]
        results.extend({"run": tag, **x} for x in summarize(data, reverse=bool(n)))
    write(HERE / "concurrent.csv", results)
    for x in results:
        print(
            x["clients"],
            "clients",
            round(x["aggregate_tps"], 1),
            "aggregate",
            round(x["median_user_tps"], 1),
            "per request",
            x["same"],
            "identical",
        )


if __name__ == "__main__":
    if sys.argv[1:] in (["--live"], ["--live", "--reverse"]):
        live("--reverse" in sys.argv)
    elif len(sys.argv) == 1:
        offline()
    else:
        raise SystemExit(
            "Use --live on the staged server or no flags to check the results offline."
        )
