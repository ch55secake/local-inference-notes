"""Replace one ordinary line with a new ticket at varied offsets in a 65K file."""

import argparse
import json
import re
import time
from pathlib import Path

from workload import (
    count,
    document,
    messages,
    question,
    read_config,
    run_one,
    suffix_length,
)

POSITIONS = (999, 995, 988, 979, 968, 955, 941, 925, 907, 886, 862, 835)
SIZE = 65536
TRIAL = 84537


def revisions(text):
    yield 1000, text, question("willow"), None, 0
    parts = text.splitlines(keepends=True)
    jobs = [i for i, line in enumerate(parts) if line.startswith("Job ")]
    for offset in POSITIONS:
        i = jobs[(len(jobs) - 1) * offset // 1000]
        before = "".join(parts[:i])
        number = str(721084 - 97 * offset)
        replacement = (
            f"Release label juniper has the six-digit ticket number {number}.\n"
        )
        if number in text or "juniper" in text:
            raise ValueError("Duplicate ticket")
        new = before + replacement + "".join(parts[i + 1 :])
        yield offset, new, question("juniper"), number, len(before)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument(
        "--cold",
        action="store_true",
        help="Isolate just the last edit in a fresh cache namespace.",
    )
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint")
    server = read_config(args.name)
    base, keys, lines = document(server[0], SIZE, TRIAL)
    template = count(server[0], "")
    with args.out.open("x") as out:
        for pos, text, tail, expected, chars in revisions(base):
            if args.cold and pos != POSITIONS[-1]:
                continue
            prefix = count(server[0], text[:chars]) - template
            start = time.perf_counter()
            tokens = suffix_length(server[0], tail)
            elapsed = 1000 * (time.perf_counter() - start)
            row = run_one(
                server,
                f"offset-{pos}",
                messages(text + tail),
                751,
                24,
                0,
                expected or keys["willow"],
                4,
                kind="edit" if chars else "willow",
                salt="independent-terminal-revision" if args.cold else None,
                permille=pos,
                prefix=prefix,
                size=SIZE,
                trial=TRIAL,
                lines=lines,
                tail_tokens=tokens,
                hint_ms=round(elapsed, 4),
            )
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
