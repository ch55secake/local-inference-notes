"""Measure a single request stream with fixed generation settings and vLLM counters."""

import argparse
import json
import re
import time
from itertools import pairwise
from pathlib import Path

from messages import request
from prefill import query_http
from trial import CASES

FIXED = [
    "Explain how a bicycle works in 500 words for a teenager, covering the gears, pedals and brakes.",
    "Describe the process of making a ceramic bowl by hand in 500 words. Start at the very beginning.",
    "Write a Python function to wrap a paragraph of prose to a given line width without breaking words. Include type hints, documentation and at least 6 unit tests.",
    "In 500 words explain why we have day and night and what determines the length of the day.",
    "Write a step by step guide for repairing a torn book cover. Include a shopping list and a short troubleshooting guide.",
    "Write a complete Python script for parsing a plain text shopping list and printing the items grouped by their category. Include 4 examples and 5 tests.",
]
FRESH = [
    "Write me a short essay about brass instruments",
    "How do mechanical watches keep time? Give two paragraphs for someone new to watches.",
    "Explain what a compiler does using a real example, briefly.",
    "Can you write me an email to Lucy about moving our Thursday meeting back 15 minutes? Include a subject line. Sign it Dan.",
    "Describe an afternoon on a city rooftop from the perspective of a garden snail. Use about 200 words.",
    "Write a short Python program that counts the number of letters in each word in a sentence and draws an ASCII bar chart.",
    "I have lots of leftover yarn, suggest three non-knitting projects I could do over the weekend. Give a materials list for each.",
    "Write me a short essay about canals",
    "Explain the difference between a list and a tuple in Python, with a short code example.",
    "Give me a friendly two-sentence message to a neighbour to ask whether the parcel on their doorstep was meant for me.",
    "Write me a short essay about the history of wallpaper",
    "Why does fresh bread smell so good? Give me the three biggest reasons without being too technical.",
]


def counters(cfg):
    result = {}
    for line in query_http(cfg, "/metrics").splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{")[0]
        if name.startswith("spec_decode_num_") and name.endswith("_total"):
            pos = re.search(r'position="(\d+)"', line)
            key = name[16:-6] + ("_" + pos[1] if pos else "")
        elif name in {
            "request_prefill_time_seconds_sum",
            "request_queue_time_seconds_sum",
            "request_prefill_time_seconds_count",
        }:
            key = name
        else:
            continue
        result[key] = float(line.split()[-1])
    return result


def prompts(kind):
    if kind == "unseen":
        for i, (group, prompt) in enumerate(
            json.loads(Path("heldout.json").read_text())
        ):
            yield group + "-" + str(i + 1), prompt, 0.7, 92910 + i, 1536
    elif kind in ("fixed", "fresh"):
        for i, prompt in enumerate(FIXED if kind == "fixed" else FRESH):
            if kind == "fixed":
                yield str(i + 1), prompt, 0, 2110 + i, 256
            else:
                yield str(i + 1), prompt, 0.7, 11340 + i, 1536
    else:
        for k in kind:
            yield k, CASES[k], 0.7, 359, 1536


def sample(tag, kind, run, quick=False):
    cfg = json.loads(Path(tag + ".local").read_text())
    n = 0
    duration = 0
    ms = 0
    steps = 0
    with Path(run + ".jsonl").open("x") as f:
        for case, prompt, temp, seed, limit in prompts(kind):
            before = counters(cfg)
            epoch = time.time()
            turns = [{"role": "user", "content": prompt}]
            r = request(cfg, turns, temp, seed, limit, quick=quick)
            counts = {k: v - before[k] for k, v in counters(cfg).items()}
            assert counts["request_prefill_time_seconds_count"] == 1, counts
            gap = max((b - a for a, b in pairwise(r["visible_chunks_ms"])), default=0)
            info = dict(
                quick=quick,
                epoch=epoch,
                case=case,
                messages=turns,
                counts=counts,
                prefill_ms=1000 * counts["request_prefill_time_seconds_sum"],
                **r,
            )
            f.write(json.dumps(info) + "\n")
            f.flush()
            elapsed = r["e2e_ms"] / 1000
            total = r["generated"]
            drafts = counts["drafts"]
            n += total
            duration += elapsed
            ms += r["chunks"][-1][0] - r["chunks"][0][0]
            steps += drafts
            print(
                f"{run} {case:>2s} {total:>4d} tokens in {elapsed:.3f}s, {r['decode_tps'] or 0:.1f} tok/s, first {r['visible_ms']:.1f}ms max gap {gap:.1f}ms, {drafts:.0f} drafts step {total / max(1, drafts):.3f}",
                flush=True,
            )
    print(
        f"{run} {n} tokens in {duration:.4f}s, {n / duration:.2f} tok/s incl wait {steps:.0f} steps of {ms / max(1, steps):.2f}ms",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument("kind")
    ap.add_argument("run")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    assert all(
        re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in [args.tag, args.run, args.kind]
    )
    sample(args.tag, args.kind, args.run, args.quick)
