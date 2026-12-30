"""Measure prompt length on a warm server. Keep the first observation of every size."""

import json
import sys
from math import isclose
from pathlib import Path
from statistics import median

SIZES = [64, 128, 256, 512, 1024, 2048, 3072, 4000]
ROOT = Path(__file__).resolve().parent


def sequence():
    for trial in range(4):
        j = 3 * trial % len(SIZES)
        for n in SIZES[j:] + SIZES[:j]:
            yield trial, n


def run():
    from prefill import measure, sized
    from track import active, read_config

    cfg = read_config("look")[0]
    if active(cfg):
        raise ValueError("Server busy")
    path = ROOT / "prefill.trace"
    with path.open("x") as f:
        prompts = {n: sized(cfg, n) for n in SIZES}
        for trial, n in sequence():
            if active(cfg):
                raise ValueError("Another client is active")
            r = measure(cfg, str(n), prompts[n], 359 + trial, 8, trial, n)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            print(
                trial,
                n,
                round(r["prefill_ms"], 2),
                round(r["visible_ms"], 2),
                flush=True,
            )


def summarize():
    from analyse import write

    data = list(map(json.loads, (ROOT / "data/prefill.trace").read_text().splitlines()))
    groups = {n: [] for n in SIZES}
    last = 0
    for (trial, n), r in zip(sequence(), data, strict=True):
        if (trial, n, 359 + trial, str(n), 8, 0.7) != (
            r["trial"],
            r["input_tokens"],
            r["seed"],
            r["case"],
            r["limit"],
            r["temperature"],
        ):
            raise ValueError("Inconsistent workload")
        if (
            r["cached"]
            or r["start"] < last
            or not 0 < r["first_token_ms"] <= r["visible_ms"] <= r["e2e_ms"]
        ):
            raise ValueError("Overlapping or invalid stream")
        last = r["end"]
        d = {k: v - r["before"][k] for k, v in r["after"].items()}
        if (
            d["request_prefill_time_seconds_count"],
            d["request_prefill_kv_computed_tokens_sum"],
            d["request_prompt_tokens_sum"],
        ) != (1, n, n):
            raise ValueError("Expected an isolated uncached prompt")
        for key, field in (
            ("prefill_ms", "request_prefill_time_seconds_sum"),
            ("queue_ms", "request_queue_time_seconds_sum"),
            ("engine_ttft_ms", "time_to_first_token_seconds_sum"),
        ):
            if not isclose(1000 * d[field], r[key], abs_tol=0.0001):
                raise ValueError(field)
        groups[n].append(r)
    out = []
    for n, rows in groups.items():
        values = {
            k: median(r[k] for r in rows[1:])
            for k in (
                "prefill_ms",
                "queue_ms",
                "first_token_ms",
                "visible_ms",
                "engine_ttft_ms",
            )
        }
        out.append(
            {
                "tokens": n,
                "first_visit_visible_ms": rows[0]["visible_ms"],
                "first_visit_prefill_ms": rows[0]["prefill_ms"],
                "repeats": len(rows) - 1,
                **values,
                "input_tps": n * 1000 / values["prefill_ms"],
            }
        )
        print(
            n,
            "tokens, median",
            round(values["prefill_ms"], 1),
            "ms prefill,",
            round(values["visible_ms"], 1),
            "ms first text",
        )
    write(ROOT / "lengths.csv", out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--live"]:
        run()
    elif len(sys.argv) == 1:
        summarize()
    else:
        raise SystemExit(
            "Use --live in the staged directory, or no arguments for the offline report."
        )
