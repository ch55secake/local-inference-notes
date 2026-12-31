"""Alternate between two 65K files, then introduce a 32K file."""

import argparse
import json
import re
import time
from pathlib import Path

from workload import document, messages, question, read_config, run_one, suffix_length

FILES = {"A": (65536, 71801), "B": (65536, 71802), "C": (32768, 71803)}
ORDER = (
    ("A", "willow"),
    ("B", "willow"),
    ("A", "amber"),
    ("B", "amber"),
    ("C", "willow"),
    ("B", "harbour"),
    ("A", "harbour"),
    ("C", "harbour"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint")
    server = read_config(args.name)
    files = {key: document(server[0], *params) for key, params in FILES.items()}
    with args.out.open("x") as out:
        for key, flag in ORDER:
            text, keys, lines = files[key]
            size, trial = FILES[key]
            tail = question(flag)
            start = time.perf_counter()
            tokens = suffix_length(server[0], tail)
            elapsed = (time.perf_counter() - start) * 1000
            row = run_one(
                server,
                f"{key}-{flag}",
                messages(text + tail),
                751,
                24,
                0,
                keys[flag],
                4,
                kind=flag,
                document=key,
                trial=trial,
                lines=lines,
                size=size,
                tail_tokens=tokens,
                hint_ms=round(elapsed, 4),
            )
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
