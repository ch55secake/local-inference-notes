"""Replay long-file questions, transcription, original writing and an edited record."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "context"))
from control import REFERENCE, SUFFIX
from dialog import suffix_length
from probe import count, document, messages, question, read_config, run_one

__all__ = [
    "REFERENCE",
    "SIZES",
    "SUFFIX",
    "WRITING",
    "changed",
    "count",
    "document",
    "messages",
    "plan",
    "question",
    "read_config",
    "run_one",
    "suffix_length",
]

SIZES = (32768, 49152, 65536)
WRITING = (
    (
        "report",
        "\nWrite a 250-word note for the engineering team about how to improve these deployment logs. Give concrete examples.",
    ),
    (
        "code",
        "\nWrite a Python script to turn these job entries into a CSV file, including the number of milliseconds, the job number, worker, city and HTTP status. Include error handling and a usage example.",
    ),
    (
        "message",
        "\nDraft a friendly 250-word onboarding message for a new teammate who will monitor these logs for the first time. Include advice on what to investigate before retrying a failed job.",
    ),
)


def changed(text, keys, key):
    old = keys[key]
    new = str(100000 + (int(old) + 307897) % 900000)
    marker = "ticket number " + old + "."
    if text.count(marker) != 1 or new in text:
        raise ValueError("Non-unique record")
    return text.replace(marker, "ticket number " + new + "."), new


def plan(text, keys, seed=0):
    for k in ("willow", "amber", "harbour"):
        yield k, text, question(k), keys[k], 24, 0, 751
    for i in range(2):
        yield f"copy{i}", text, SUFFIX, REFERENCE, 256, 0, 751
    for i, (kind, tail) in enumerate(WRITING):
        yield kind, text, tail, None, 320, 0.7, 359 + seed + i * 229
    new, tag = changed(text, keys, "harbour")
    yield "edit", new, question("harbour"), tag, 24, 0, 751
    yield "restore", text, question("harbour"), keys["harbour"], 24, 0, 751


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    p.add_argument("--trial", type=int, default=4187)
    p.add_argument("--drafts", type=int, default=4, choices=[2, 3, 4, 6])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Expected a simple run name.")
    server = read_config(args.name)
    with args.out.open("x") as out:
        for n in args.sizes:
            base, keys, lines = document(server[0], n, args.trial)
            for kind, text, tail, expected, limit, temp, seed in plan(
                base, keys, args.seed
            ):
                t = time.perf_counter()
                tokens = suffix_length(server[0], tail)
                elapsed = 1000 * (time.perf_counter() - t)
                if not tokens:
                    raise RuntimeError("No token count")
                row = run_one(
                    server,
                    f"{n}-{kind}",
                    messages(text + tail),
                    seed,
                    limit,
                    temp,
                    expected,
                    args.drafts,
                    kind=kind,
                    trial=args.trial,
                    size=n,
                    lines=lines,
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
                if kind == "willow" and (row["reused"] or row["input_tokens"] != n):
                    raise ValueError("Expected a fresh prompt of known size")
                print(
                    json.dumps(row, separators=(",", ":"), ensure_ascii=False),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    main()
