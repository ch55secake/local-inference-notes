"""Replay the plan offline and fail on incomplete, reordered or inconsistent evidence."""

import argparse
import contextlib
import csv
import itertools
import json
import sys
from pathlib import Path

import analyse

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "warm"


def planned(suite, widths, greedy, repeats=1, limit=None):
    sys.path.append(str(BASE))
    try:
        from bench import generate, parse_widths

        with contextlib.chdir(BASE if suite == "final" else HERE):
            return list(generate(suite, parse_widths(widths), repeats, limit, greedy))
    finally:
        sys.path.pop()


def check_complete(rows, plan):
    if len(rows) != len(plan) or not rows:
        raise ValueError(f"Expected {len(plan)} responses, got {len(rows)}")
    from run import repeated

    for r, expected in zip(rows, plan, strict=True):
        analyse.validate(r)
        for name, val in expected.items():
            key = {"text": "prompt", "cap": "limit"}.get(name, name)
            if r[key] != val:
                raise ValueError(f"Changed {name} in {r['case']}")
        if ("correct" in r) != (r["expected"] is not None):
            raise ValueError("Missing or spurious answer score")
        if r["words"] != len(r["reply"].split()) or repeated(r["reply"]) != (
            r["dup12"],
            r["max_copy"],
        ):
            raise ValueError("Incorrect word or repetition count")
        visible = r["visible_chunks_ms"]
        delta = max((b - a for a, b in itertools.pairwise(visible)), default=0)
        if not (
            visible[0] == r["visible_ms"]
            and visible[-1] <= r["e2e_ms"]
            and abs(delta - r["max_gap_ms"]) <= 0.000051
            and r["chunks"][0][0] == r["first_token_ms"]
        ):
            raise ValueError("Invalid chunk timing")
        c = r["counts"]
        if r["k"] != -1 and any(
            c.get(f"verified_tokens_per_pos_{i}", 0)
            != (c["drafts"] if i < (r["k"] or 4) else 0)
            for i in range(8)
        ):
            raise ValueError("Inconsistent verification by position")
    analyse.group_pairs(rows)
    if any(x["end"] > y["start"] for x, y in itertools.pairwise(rows)):
        raise ValueError("Two requests overlapped")


def gpu_report(path):
    with path.open() as f:
        samples = list(csv.reader(f, skipinitialspace=True))
    if not samples or any(len(s) != 7 for s in samples):
        raise ValueError(f"Invalid GPU samples in {path.name}")
    return {
        "run": path.stem,
        "samples": len(samples),
        "max_c": max(float(s[1]) for s in samples),
        "peak_w": max(float(s[2]) for s in samples),
        "max_vram_mib": max(float(s[4]) for s in samples),
        "thermal_samples": sum(s[6] == "Active" for s in samples),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--partial",
        action="store_true",
        help="Allow planned files that are still pending.",
    )
    args = ap.parse_args()
    protocol = json.loads((HERE / "protocol.json").read_text())
    results = {p.stem: p for p in (HERE / "data").glob("*.jsonl")}
    if set(results) - set(protocol) or (
        not args.partial and set(protocol) != set(results)
    ):
        raise ValueError("Dataset mismatch " + str(set(protocol) ^ set(results)))
    times = []
    total = 0
    samples = []
    for name, conditions in protocol.items():
        if name not in results:
            continue
        rows = list(map(json.loads, results[name].read_text().splitlines()))
        check_complete(rows, planned(*conditions))
        times.append((rows[0]["start"], rows[-1]["end"]))
        total += len(rows)
        gpu = gpu_report(results[name].with_suffix(".gpu"))
        samples.append(gpu)
        print(
            name,
            len(rows),
            "responses",
            gpu["max_c"],
            "C",
            gpu["thermal_samples"],
            "samples with thermal slowdown",
        )
    for name in ("prefill", "concurrent", "concurrentback"):
        trace = HERE / "data" / (name + ".trace")
        if args.partial and not trace.exists():
            continue
        rows = list(map(json.loads, trace.read_text().splitlines()))
        if name == "prefill":
            from lengths import summarize as check_prefill

            check_prefill()
            total += len(rows)
        else:
            from concurrent_chat import summarize as check_concurrency

            check_concurrency(rows, reverse=name == "concurrentback")
            total += sum(len(r["rows"]) for r in rows)
        times.append((rows[0]["start"], rows[-1]["end"]))
        samples.append(gpu_report(trace.with_suffix(".gpu")))
    position = HERE / "data/position.trace"
    if position.is_file() or not args.partial:
        from placement import load

        rows = load()
        total += len(rows)
        times.append((rows[0]["start"], rows[-1]["end"]))
        samples.append(gpu_report(position.with_suffix(".gpu")))
    for edits, file in ((False, "client.trace"), (True, "edits-cli.trace")):
        if args.partial and not (HERE / "data" / file).is_file():
            continue
        from client_check import offline

        rows = offline(edits)
        total += len(rows)
        times.append((rows[0]["start"], rows[-1]["end"]))
    if any(x[1] > y[0] for x, y in itertools.pairwise(sorted(times))):
        raise ValueError("Runs overlapped")
    if samples:
        analyse.write(HERE / "gpu.csv", samples)
    print(total, "validated replies across", len(times), "runs")


if __name__ == "__main__":
    main()
