"""Check saved vLLM histogram deltas and summarise sequential prefill times."""

import csv
import json
from itertools import pairwise
from math import isclose
from pathlib import Path
from statistics import median

from messages import cases

HERE = Path(__file__).resolve().parent
ROOT = HERE / "prefill"
LENGTHS = (64, 128, 256, 512, 1024, 2048, 3072, 4000)


def read(file):
    return list(map(json.loads, file.read_text().splitlines()))


def check(rows):
    for a, b in pairwise(rows):
        assert a["end"] <= b["start"]
        assert a["after"] == b["before"]
    for r in rows:
        before, after = r["before"], r["after"]
        delta = {k: v - before[k] for k, v in after.items()}
        assert delta["request_prefill_time_seconds_count"] == 1
        assert delta["request_prompt_tokens_sum"] == r["input_tokens"]
        assert delta["request_prefill_kv_computed_tokens_sum"] == r["input_tokens"]
        for value, metric in (
            ("prefill_ms", "request_prefill_time_seconds_sum"),
            ("queue_ms", "request_queue_time_seconds_sum"),
            ("engine_ttft_ms", "time_to_first_token_seconds_sum"),
        ):
            assert isclose(r[value], 1000 * delta[metric])
        assert r["temperature"] == 0.7
        assert r["prefill_ms"] > 0
        assert 0 <= r["queue_ms"]
        assert r["first_token_ms"] <= r["visible_ms"] <= r["e2e_ms"]
        assert isclose(1000 * (r["end"] - r["start"]), r["e2e_ms"], abs_tol=0.00006)
        assert 0 < r["generated"] <= r["limit"]


def stats(name, group, rows):
    inputs = [r["input_tokens"] for r in rows]
    times = [r["prefill_ms"] for r in rows]
    total_ms = sum(r["e2e_ms"] for r in rows)
    return {
        "profile": name,
        "workload": group,
        "n": len(rows),
        "min_input": min(inputs),
        "median_input": median(inputs),
        "max_input": max(inputs),
        "median_prefill_ms": round(median(times), 3),
        "median_queue_ms": round(median(r["queue_ms"] for r in rows), 3),
        "median_first_token_ms": round(median(r["first_token_ms"] for r in rows), 3),
        "median_first_visible_ms": round(median(r["visible_ms"] for r in rows), 3),
        "min_prefill_ms": round(min(times), 3),
        "max_prefill_ms": round(max(times), 3),
        "total_prefill_ms": round(sum(times), 3),
        "total_input": sum(inputs),
        "input_tokens_per_prefill_second": round(sum(inputs) * 1000 / sum(times), 2),
        "total_request_ms": round(total_ms, 3),
        "prefill_pct_of_request_time": round(100 * sum(times) / total_ms, 3),
    }


def main():
    expected = list(cases())
    summary = []
    all_requests = []
    for name in ("plain", "tuned", "head"):
        rows = read(ROOT / f"{name}-chat.jsonl")
        base = read(HERE / "results" / (name + "7.jsonl"))
        check(rows)
        assert len(rows) == len(expected) == len(base) == 24
        for i, (r, (case, turns), orig) in enumerate(zip(rows, expected, base)):
            assert case == r["case"] == orig["case"]
            assert turns == orig["messages"]
            assert orig["input_tokens"] == r["input_tokens"]
            assert r["seed"] == orig["seed"] == 359 + i
            assert r["limit"] == orig["limit"] == 1536
            assert r["trial"] == 1
            assert r["finish"] == "stop"
        summary.append(stats(name, "messages", rows))
        all_requests.extend(rows)
    rows = read(ROOT / "tuned-lengths.jsonl")
    check(rows)
    assert len(rows) == len(LENGTHS) ** 2
    for i, r in enumerate(rows):
        n = LENGTHS[(i // 8 + i % 8) % 8]
        assert r["case"] == str(n) and r["input_tokens"] == n
        assert (
            r["seed"] == 359 + i // 8 and r["trial"] == 1 + i // 8 and r["limit"] == 8
        )
    for n in LENGTHS:
        summary.append(
            stats("tuned", "synthetic", [r for r in rows if r["input_tokens"] == n])
        )
    all_requests.extend(rows)
    assert all(
        a["end"] <= b["start"]
        for a, b in pairwise(sorted(all_requests, key=lambda r: r["start"]))
    )
    with (ROOT / "summary.csv").open("w") as out:
        table = csv.DictWriter(out, fieldnames=summary[0].keys(), lineterminator="\n")
        table.writeheader()
        table.writerows(summary)
    print(
        f"Verified {len(all_requests)} non-overlapping requests and their prefill metrics."
    )


if __name__ == "__main__":
    main()
