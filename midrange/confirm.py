"""Independent, non-round input sizes and new writing prompts for confirmation."""

import argparse
import json
import re
import time
from pathlib import Path

from workload import document, messages, question, read_config, run_one, suffix_length

SIZES = (33349, 48925, 65319)
TRIAL = 81103
TASKS = (
    (
        "handoff",
        "Write a handover for the person taking the next shift. Use about 130 words. Give one specific example from the records and avoid guessing what caused the failures.",
    ),
    (
        "extract",
        "Write a single Python function that takes one ordinary Job line as text and returns a dict with the job ID, duration, worker, location and status code. Ignore release markers. Include a docstring and a test.",
    ),
    (
        "latency",
        "In three short paragraphs for an engineering lead, explain why the slowest job alone is a poor basis for a deployment alert. Propose a practical alternative that uses these records.",
    ),
    (
        "schema",
        "Write a SQLite table definition for these job records. Add two useful indexes and an example query for the ten slowest jobs with status 503. Return SQL with comments.",
    ),
    (
        "review",
        "A teammate plans to retry every job with a status above 299. Explain the problems with that rule and draft a safer review checklist in 150 words or fewer.",
    ),
    (
        "shell",
        "Write a Bash script using awk to count the observed HTTP statuses from Job lines. Read from standard input, ignore unrelated lines and sort by status. Show a small example of usage.",
    ),
)


def cases(size, base, keys):
    for key in ("willow", "amber", "harbour"):
        yield key, question(key), 751, 24, 0, keys[key]
    # Keep decoding modes interleaved and reverse order in the middle file.
    for i, (key, instruction) in enumerate(TASKS):
        for temp in (0, 0.7) if (i + SIZES.index(size)) % 2 == 0 else (0.7, 0):
            yield key, "\n" + instruction, 11939 + size + i, 512, temp, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--drafts", type=int, default=4, choices=[2, 3, 4, 6, 8])
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint")
    server = read_config(args.name)
    with args.out.open("x") as out:
        for size in SIZES:
            text, keys, lines = document(server[0], size, TRIAL)
            for kind, suffix, seed, limit, temp, expected in cases(size, text, keys):
                t = time.perf_counter()
                tokens = suffix_length(server[0], suffix)
                elapsed = 1000 * (time.perf_counter() - t)
                if not tokens:
                    raise RuntimeError("Missing suffix length")
                row = run_one(
                    server,
                    f"{size}-{kind}-{temp}",
                    messages(text + suffix),
                    seed,
                    limit,
                    temp,
                    expected,
                    args.drafts,
                    kind=kind,
                    trial=TRIAL,
                    size=size,
                    lines=lines,
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
                if kind == "willow" and (row["input_tokens"] != size or row["reused"]):
                    raise ValueError("Expected a fresh document")
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
