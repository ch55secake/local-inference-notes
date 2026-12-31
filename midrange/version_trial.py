"""Change a ticket inside the partially shared page and revisit earlier versions."""

import argparse
import json
import re
import time
from pathlib import Path

import input_trial
from probe import source
from workload import (
    SIZES,
    count,
    document,
    messages,
    question,
    read_config,
    run_one,
    suffix_length,
)

TRIAL = 872241
NUMBERS = {"A": "237541", "B": "568629", "C": "812392"}
ORDER = "AABACBCA"


def length(size):
    # Put the usual final checkpoint inside the question. The preceding
    # 64-token boundary lies 448 positions into the page.
    return ((size - 524) // 576) * 576 + 524


def insert(text, key):
    if key in text:
        raise ValueError("Ticket already present")
    head, *tail = text.rsplit("\nJob ", 5)
    line = f"Release label iris has the six-digit ticket number {key}."
    return head + "\n" + line + "\nJob " + "\nJob ".join(tail)


def tasks(size, lines, padding):
    text, keys = source(f"R{TRIAL}-{length(size) - 48}", lines)
    for step, version in enumerate(ORDER):
        label = "iris" if step else "willow"
        doc = insert(text, NUMBERS[version]) + " ok" * padding
        suffix = question(label)
        answer = NUMBERS[version] if step else keys["willow"]
        yield step, version, doc, suffix, answer


def fit(cfg, size):
    n = length(size)
    _, _, lines = document(cfg, n - 48, TRIAL)
    _, _, doc, tail, _ = next(tasks(size, lines, 0))
    padding = n - count(cfg, doc + tail)
    # Padding can split a token spanning the two adjacent newlines.
    padding -= count(cfg, doc + " ok" * padding + tail) - n
    if not 0 <= padding < 128:
        raise ValueError("Unexpected padding")
    plans = list(tasks(size, lines, padding))
    if count(cfg, plans[0][2] + plans[0][3]) != n:
        raise ValueError("Incorrect length")
    # Count includes the template, so keep a margin on either side.
    change = count(cfg, plans[0][2].split(NUMBERS["A"])[0])
    if not n - 500 < change < n - 128:
        raise ValueError("Ticket outside intended interval")
    return lines, padding, change, plans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.name):
        raise ValueError("Invalid run name")
    server = read_config(a.name)
    with a.out.open("x") as f, input_trial.use_blocks():
        for size in SIZES:
            lines, pad, change, plans = fit(server[0], size)
            for step, version, doc, tail, answer in plans:
                start = time.perf_counter()
                suffix = suffix_length(server[0], tail)
                elapsed = (time.perf_counter() - start) * 1000
                if not suffix:
                    raise ValueError("Missing suffix count")
                row = run_one(
                    server,
                    f"{size}-{step}-{version}",
                    messages(doc + tail),
                    751,
                    24,
                    0,
                    answer,
                    4,
                    size=size,
                    lines=lines,
                    padding=pad,
                    position=change,
                    step=step,
                    version=version,
                    tail_tokens=suffix,
                    hint_ms=round(elapsed, 4),
                    salt=f"file-fork-{size}",
                )
                print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                if step == 0 and (
                    row["input_tokens"] != length(size) or row["reused"] != 0
                ):
                    raise ValueError("Expected a new file")
                if step in (2, 4) and row["reused"] > length(size) - 524:
                    raise ValueError("Hit beyond the page containing the new ticket")


if __name__ == "__main__":
    main()
