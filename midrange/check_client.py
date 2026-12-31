"""Test a changing document in the installed interactive Focus client."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from try_file import exercise


def fixture(size):
    from results import DATA, alone, by_size, load, recover
    from workload import changed, question

    initial = alone(by_size(load(DATA / "aligned", "main"), size), "willow")
    base, keys = recover(4187, size, initial["lines"], initial["sha256"])
    new, number = changed(base, keys, "harbour")
    return [
        base,
        new,
        question("harbour").strip(),
        keys["harbour"],
        number,
        question("amber").strip(),
        keys["amber"],
    ]


def function_fixture():
    from output_trial import tasks
    from source_trials import archive, collect

    _, source, instruction, answer, _ = next(
        item for item in tasks("examples") if item[0] == "metrics"
    )
    return [archive(32768, collect()), source, instruction, answer]


def edit(name, doc, sample):
    context, source, instruction, want = sample
    doc.write_text(context)
    result = subprocess.run(
        [
            sys.executable,
            "-SB",
            "ask9.py",
            name,
            "--context",
            str(doc),
            "--edit",
            instruction,
            "--bare-function",
            "--gaps",
        ],
        input=source,
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=180,
    )
    if result.stdout.strip() != want.strip():
        raise RuntimeError("Suggestion did not match the expected change")
    print("The complete edited function matched.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?")
    p.add_argument("--prepare", action="store_true")
    p.add_argument(
        "--function",
        action="store_true",
        help="Test an independent Python edit with an attached project.",
    )
    p.add_argument("--size", type=int, choices=(32768, 49152, 65536), default=32768)
    args = p.parse_args()
    if args.prepare:
        print(json.dumps(function_fixture() if args.function else fixture(args.size)))
        return
    if not args.name or not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Supply the server name in its own client directory")
    os.umask(0o077)

    def expire(*_):
        raise TimeoutError("Client test timed out")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(210)
    with tempfile.TemporaryDirectory() as temp:
        run = edit if args.function else exercise
        run(args.name, Path(temp) / "records.txt", json.load(sys.stdin))


if __name__ == "__main__":
    main()
