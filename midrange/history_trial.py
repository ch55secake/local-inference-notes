"""Keep a real terminal chat open for eight turns on one log, without a reset."""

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
import recall
import try_edit
from workload import question

SIZE = 49152
FILES = (734280, 734281)
SHA = "70a459d927341655b40e5d8cfd57df5a1114d72b35a769b10df8acafbdf49384"
REQUESTS = (
    "Write a 200-word introduction to these deployment logs for a new engineer. Focus on the format.",
    "Now write a small Python script for finding a ticket by release label. Include an example and two tests.",
    "Explain how to adapt that script to search a large directory of monthly logs. Provide a complete revised implementation.",
    "Draft a short user manual for the revised implementation, including example commands and a troubleshooting section. Aim for 400 words.",
)


def plan():
    for j, trial in enumerate(FILES):
        for order in range(2):
            mode = ("normal", "retain")[j ^ order]
            yield trial, order, mode


def prompts(trial):
    doc, keys = recall.archive(SIZE, trial)
    doc = doc.removesuffix("\n\n")
    checks = recall.LABELS[(trial - FILES[0]) * 4 :][:4]
    tasks = [("open", question("willow").strip(), keys["willow"])]
    for text, label in zip(REQUESTS, checks, strict=True):
        tasks.extend(
            [("write", text, None), ("ticket", question(label).strip(), keys[label])]
        )
    return doc, tasks


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def timeout(*_):
    raise TimeoutError("Timed out waiting for measured terminal")


def receive(proc, out, offset):
    # The client flushes printed output before writing its final timing line.
    # This gives us a response boundary without a separator in the user text.
    lines = []
    while len(lines) < 28:
        line = proc.stderr.readline()
        if not line or "Request rejected." in line or "Using plain history" in line:
            raise RuntimeError(f"Unexpected terminal response {line[:160]}")
        lines.append(line)
        if " ms to first text," in line and "finish " in line:
            break
    out.seek(offset)
    answer = out.read().decode()
    if not answer.endswith("\n"):
        raise ValueError("Incomplete terminal reply")
    log = "".join(lines)
    result = try_edit.result(log, answer)
    return result, answer[:-1], log


def exercise(name, trial, order, mode):
    doc, tasks = prompts(trial)
    flags = ["--retain-header"] if mode == "retain" else []
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as out:
        path = Path(tmp) / "context.txt"
        path.write_text(doc)
        cmd = [
            sys.executable,
            "-SB",
            "ask_history.py",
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
            "1024",
            *flags,
        ]
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        ) as proc:
            try:
                history = []
                for i, (kind, prompt, expected) in enumerate(tasks):
                    if "\n" in prompt:
                        raise ValueError("Expected a single-line prompt")
                    before = time.perf_counter()
                    quiet.before(f"history-{trial}-{order}-{i}", Path("holds.log"))
                    offset = out.tell()
                    if i == 1:
                        proc.stdin.write(":reset\n")
                        proc.stdin.flush()
                        history = []
                    start = time.perf_counter()
                    epoch = time.time()
                    signal.alarm(240)
                    try:
                        proc.stdin.write(prompt + "\n")
                        proc.stdin.flush()
                        result, raw, log = receive(proc, out, offset)
                    finally:
                        signal.alarm(0)
                    elapsed = time.perf_counter() - start
                    if bool("Turn history cleared." in log) != (i == 1):
                        raise ValueError("Missing reset")
                    if bool("Keeping the fixed" in log) != (
                        mode == "retain" and i == 0
                    ):
                        raise ValueError("Incorrect mode")
                    item = {
                        "trial": trial,
                        "order": order,
                        "mode": mode,
                        "index": i,
                        "kind": kind,
                        "prompt": prompt,
                        "expected": expected,
                        "context": digest(doc),
                        "history": digest(json.dumps(history, ensure_ascii=False)),
                        "checks_s": round(start - before, 6),
                        "wall_s": round(elapsed, 6),
                        "epoch": round(epoch, 6),
                        **result,
                        "reply": raw,
                    }
                    print(json.dumps(item, separators=(",", ":")), flush=True)
                    history.extend([prompt, raw])
                proc.stdin.close()
                if proc.wait(timeout=20):
                    raise RuntimeError("Client exit")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not all(
        os.getenv(k) == "1" for k in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("Use the supervised loopback service")
    script = Path("ask_history.py")
    if script.is_symlink() or hashlib.sha256(script.read_bytes()).hexdigest() != SHA:
        raise RuntimeError("Expected the measured history client")
    signal.signal(signal.SIGALRM, timeout)
    for run in plan():
        exercise(args.name, *run)


if __name__ == "__main__":
    main()
