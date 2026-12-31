"""Alternate two live Focus Pair terminals on different local logs, one request at a time."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import history_trial
import quiet
import recall
from workload import question

LIMIT = 896
SEEDS = (430218, 430219)
WRITING = (
    "Write onboarding notes for a new engineer who must find a release in this deployment log. Include three examples and common mistakes.",
    "Write a Python function that scans the attached log for a release by name and reports each matching ticket. Include examples and tests.",
    "Design a read-only index for the deployment log. Explain the format, lookup steps, handling of duplicates, validation and updates.",
    "Draft a Python command line tool to list the releases and their tickets in this file. Include a help message and a usage example.",
    "Review your proposed tool. List concrete failure cases in parsing and show revised Python code to address them.",
    "Write the user manual for this revised tool. Include setup, usage, error recovery and examples for a new engineer.",
)


def files(block):
    sizes = (49152, 65536)
    return {
        size: recall.archive(size, SEEDS[block]) for size in sizes[:: 1 - 2 * block]
    }


def plan(block):
    """Four exchanges per file start fresh. The last two continue the fourth."""
    docs = files(block)
    for size, (_, keys) in docs.items():
        yield size, 0, "open", False, question("willow").strip(), keys["willow"]
    for i, prompt in enumerate(WRITING, 1):
        for size, (_, keys) in docs.items():
            yield size, i, "write", i <= 4, prompt, None
            key = recall.LABELS[i - 1 + 6 * block]
            yield size, i, "ticket", False, question(key).strip(), keys[key]


def command(name, path, keep):
    return [
        sys.executable,
        "-SB",
        "ask9.py",
        name,
        "--chat",
        "--context",
        str(path),
        "--gaps",
        "--temperature",
        "0",
        "--seed",
        "731",
        "--drafts",
        "4",
        "--max-tokens",
        str(LIMIT),
    ] + (["--keep-file"] if keep else [])


def history_hash(turns):
    return history_trial.digest(json.dumps(turns, ensure_ascii=False))


@contextmanager
def terminal(name, path, keep):
    with (
        tempfile.TemporaryFile() as stream,
        subprocess.Popen(
            command(name, path, keep),
            stdin=subprocess.PIPE,
            stdout=stream,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        ) as child,
    ):
        try:
            yield child, stream
            child.stdin.close()
            if child.wait(timeout=20):
                raise RuntimeError("Chat client exit")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def run(name, replica, block):
    keep = replica ^ block
    opened = files(block)
    histories = {size: [] for size in opened}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        streams = {}
        for size, (doc, _) in opened.items():
            p = Path(tmp) / f"log-{size}.txt"
            p.write_text(doc.removesuffix("\n\n"))
            streams[size] = stack.enter_context(terminal(name, p, keep))
        for index, (size, step, kind, reset, prompt, expected) in enumerate(
            plan(block)
        ):
            case = f"pair-{replica}-{block}-{index}"
            proc, out = streams[size]
            timeline = histories[size]
            if "\n" in prompt:
                raise ValueError("Expected a single input line")
            before = time.perf_counter()
            quiet.before(case, Path("holds.log"))
            offset = out.tell()
            if reset:
                timeline.clear()
            fingerprint = history_hash(timeline)
            start = time.perf_counter()
            epoch = time.time()
            signal.alarm(240)
            try:
                proc.stdin.write((":reset\n" if reset else "") + prompt + "\n")
                proc.stdin.flush()
                fields, reply, log = history_trial.receive(proc, out, offset)
            finally:
                signal.alarm(0)
            end = time.perf_counter()
            if ("Turn history cleared." in log) != reset:
                raise RuntimeError("Unexpected reset")
            data = {
                "case": case,
                "replica": replica,
                "block": block,
                "keep": keep,
                "size": size,
                "step": step,
                "kind": kind,
                "reset": reset,
                "document": history_trial.digest(opened[size][0].removesuffix("\n\n")),
                "history": fingerprint,
                "prompt": prompt,
                "expected": expected,
                "start": start,
                "end": end,
                "epoch": epoch,
                "checks_s": start - before,
                **fields,
                "reply": reply,
            }
            print(json.dumps(data, separators=(",", ":")), flush=True)
            timeline.extend([prompt, reply])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--replica", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not all(
        os.environ.get(k) == "1" for k in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("Use a supervised local worker and a simple server name.")
    signal.signal(signal.SIGALRM, history_trial.timeout)
    for block in (0, 1):
        run(args.name, args.replica, block)


if __name__ == "__main__":
    main()
