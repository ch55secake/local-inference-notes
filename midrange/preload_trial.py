"""Time two normal terminal turns, including any wait for an optional file read."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import quiet

SIZES = (32768, 49152, 65536)
DELAYS = (0, 10, 38)


def plan():
    # Each length occurs in each position, with all three input delays.
    for i in range(3):
        for j in range(3):
            k = 3 * i + j
            size = SIZES[(i + j) % 3]
            delay = DELAYS[(2 * i + j) % 3]
            modes = ("plain", "preload")
            for order, mode in enumerate(modes if k % 2 == 0 else modes[::-1]):
                yield {
                    "pair": k + 1,
                    "size": size,
                    "delay": delay,
                    "mode": mode,
                    "order": order,
                    "case": f"read-{size}-{delay}-{mode}",
                    "salt": f"typing-{1 + k}-{order}",
                }


def client(name, path, entry):
    return [
        sys.executable,
        "-SB",
        "ask9.py",
        name,
        "--chat",
        "--context",
        str(path),
        "--keep-file",
        "--gaps",
        "--temperature",
        "0",
        "--max-tokens",
        "24",
        "--cache-group",
        entry["salt"],
        *(["--preload"] if entry["mode"] == "preload" else []),
    ]


def exchange(process, prompt):
    submitted = time.perf_counter()
    print(prompt, file=process.stdin, flush=True)
    lines = []
    for s in process.stdout:
        lines.append(s)
        if re.search(r"tokens in [0-9.]+ s .*finish [a-z]+", s):
            return submitted, time.perf_counter(), "".join(lines)
    raise RuntimeError("Incomplete command output: " + "".join(lines)[-400:])


def measure(name, path, launch, entry, fixture):
    prompt, _, _, follow, _ = fixture
    begin = time.perf_counter()
    with subprocess.Popen(
        client(name, path, entry),
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        try:
            greeting = []
            for line in process.stdout:
                greeting.append(line)
                if line.startswith("Chat remembers"):
                    break
            else:
                raise RuntimeError("Could not open client: " + "".join(greeting)[-450:])
            ready = time.perf_counter()
            if entry["delay"]:
                time.sleep(entry["delay"])
            turns = []
            for question in (prompt, follow):
                stamp, end, log = exchange(process, question)
                turns.append({"submit": stamp, "end": end, "log": log})
            process.stdin.close()
            rest = process.stdout.read()
            if process.wait(timeout=10) != 0:
                raise RuntimeError("The command exited with a failure")
            return {
                **entry,
                "attachment": hashlib.sha256(path.read_bytes()).hexdigest(),
                "checked": launch,
                "begin": begin,
                "ready": ready,
                "exit": time.perf_counter(),
                "greeting": "".join(greeting),
                "turns": turns,
                "rest": rest,
            }
        finally:
            if process.poll() is None:
                process.terminate()


def parse(log):
    n, hit = re.search(
        r"^([\d,]+) input tokens, ([\d,]+) reused\.", log, re.MULTILINE
    ).groups()
    first = int(re.search(r"^(\d+) ms to first reported token\.", log, re.MULTILINE)[1])
    text, count, elapsed, finish = re.search(
        r"^(\d+) ms to first text, (?:[^\n]*?while streaming, )?(\d+) tokens in ([0-9.]+) s [^\n]*finish (\w+)$",
        log,
        re.MULTILINE,
    ).groups()
    reply = [
        s
        for s in log.splitlines()
        if s.strip()
        and not s.startswith(
            (
                "Text gaps in ms,",
                "File preload",
                "Skipped file preload",
                "Client setup took",
            )
        )
        and not re.match(r"^[\d,]+ (input tokens,|ms to first )", s)
    ]
    if not reply:
        raise ValueError("No reply")
    return {
        "input": int(n.replace(",", "")),
        "reused": int(hit.replace(",", "")),
        "token_ms": first,
        "text_ms": int(text),
        "completion": int(count),
        "total_s": float(elapsed),
        "finish": finish,
        "reply": "\n".join(reply),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid private server name")
    os.umask(0o077)

    def expired(*_):
        raise TimeoutError("The chat timing exercise timed out")

    signal.signal(signal.SIGALRM, expired)
    with tempfile.TemporaryDirectory() as d, args.out.open("x") as data:
        path = Path(d) / "attachment.txt"
        for e in plan():
            raw = Path("samples", str(e["size"]) + ".json")
            text, *items = json.loads(raw.read_bytes())
            path.write_text(text, encoding="utf-8")
            checked = time.perf_counter()
            quiet.before(e["case"], Path("holds.log"))
            signal.alarm(180)
            try:
                trial = measure(args.name, path, checked, e, items)
            finally:
                signal.alarm(0)
            print(json.dumps(trial, separators=(",", ":")), file=data, flush=True)
            a, b = (parse(t["log"]) for t in trial["turns"])
            print(
                e["case"],
                a["input"],
                a["reused"],
                a["text_ms"],
                b["text_ms"],
                a["reply"] == items[1],
                b["reply"] == items[4],
                flush=True,
            )


if __name__ == "__main__":
    main()
