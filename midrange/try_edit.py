"""Try a Python edit against an attached project, or time the 36 pairs."""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import quiet
from target import unfence

HERE = Path(__file__).resolve().parent
SIZES = (32768, 49152, 65536)
PRIME = {
    "id": "load",
    "instruction": "Use 30 as the default period.",
    "source": "def cooldown(period=10):\n    return period",
    "expected": "def cooldown(period=30):\n    return period",
}


def result(log, answer):
    def fields(pattern):
        match = re.search(pattern, log)
        if not match:
            raise ValueError("Incomplete edit command report")
        return match.groups()

    used, cached = fields(r"([\d,]+) input tokens, ([\d,]+) reused")
    (first,) = fields(r"(\d+) ms to first reported token")
    visible, tokens, seconds, finish = fields(
        r"(\d+) ms to first text, .*?(\d+) tokens in ([\d.]+) s .*?finish (\w+)"
    )
    return {
        "input": int(used.replace(",", "")),
        "reused": int(cached.replace(",", "")),
        "first_token_ms": int(first),
        "first_text_ms": int(visible),
        "client_s": float(seconds),
        "output": int(tokens),
        "finish": finish,
        "reply": answer.strip(),
    }


def plan(n, cases):
    for slot in (0, 1):
        yield PRIME, slot, slot, ("neural", "source")[slot]
    order = list(itertools.product((0, 1), (0, 1))) * 3
    rng = random.Random(n + 930112)
    rng.shuffle(order)
    for task, (slot, method) in zip(cases, order, strict=True):
        for turn in (0, 1):
            yield task, turn, slot ^ turn, ("neural", "source")[method ^ turn]


def run(name, n, task, slot, turn, mode):
    group = f"editor-{n}-{slot}"
    path = HERE / "samples" / f"project-{n}.txt"
    cmd = [
        sys.executable,
        "-SB",
        str(HERE / "ask9.py"),
        name,
        "--context",
        str(path),
        "--edit",
        task["instruction"],
        "--cache-group",
        group,
        "--gaps",
        "--seed",
        "731",
    ]
    if mode == "source":
        cmd.append("--source-drafts")
    start = time.perf_counter()
    if any(
        os.environ.get(key) == "1" for key in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        quiet.before(f"{n}-{slot}-{task['id']}-{mode}", HERE / "holds.log")
    sent = time.perf_counter()
    response = subprocess.run(
        cmd,
        cwd=HERE,
        input=task["source"] + "\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=950,
    )
    elapsed = time.perf_counter() - sent
    if response.returncode:
        raise RuntimeError(response.stderr.strip() or "Edit command failed")
    return {
        "size": n,
        "case": task["id"],
        "turn": turn,
        "slot": slot,
        "mode": mode,
        "project_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(task["source"].encode()).hexdigest(),
        "instruction": task["instruction"],
        "group": group,
        "command_s": round(elapsed, 6),
        "checks_s": round(sent - start, 6),
        **result(response.stderr, response.stdout),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--size", type=int, choices=SIZES)
    p.add_argument(
        "--compare", action="store_true", help="Run the paired terminal trial."
    )
    p.add_argument(
        "--json", action="store_true", help="Print the measured replies as JSON lines."
    )
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint name")
    cases = json.loads((HERE / "samples/changes.json").read_text())
    if not args.compare:
        n = args.size or SIZES[0]
        task = cases[5]
        response = run(args.name, n, task, 0, 0, "source")
        exact = (
            response["finish"] == "stop"
            and unfence(response["reply"]) == task["expected"]
        )
        if args.json:
            print(json.dumps(response))
        else:
            print(task["instruction"], "\n")
            print(response["reply"])
            print(
                f"\nExact match after removing an outer fence = {exact}. Total {response['command_s']:.3f} s."
            )
        return 0 if exact else 1
    totals = {mode: [0, 0, 0] for mode in ("neural", "source")}
    for n in [args.size] if args.size else SIZES:
        for task, turn, slot, mode in plan(n, cases):
            r = run(args.name, n, task, slot, turn, mode)
            exact = r["finish"] == "stop" and unfence(r["reply"]) == task["expected"]
            if task is not PRIME:
                item = totals[mode]
                item[0] += 1
                item[1] += int(exact)
                item[2] += r["command_s"]
            if args.json:
                print(json.dumps(r, separators=(",", ":")), flush=True)
            else:
                print(
                    f"{n:>6,} {mode:6} {task['id']:<28} {r['command_s']:7.3f} s  {'match' if exact else 'different'}",
                    flush=True,
                )
    if not args.json:
        print(
            "\nTimed commands including startup. Initial loads and checks are separate."
        )
        for mode, (all_rows, passed, seconds) in totals.items():
            print(f"{mode:6} {passed} of {all_rows} exact, {seconds:.3f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
