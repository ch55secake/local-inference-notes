"""Vary one late ticket and the prompt ending across 16 strata per file."""

import argparse
import json
import random
import re
import time
from pathlib import Path

import input_trial
import version_trial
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

TRIAL = 911713
PROFILES = ("offset64", "offset16", "offset32")
REVISIONS = 16


def target(size):
    # Keep the new marker and the different prompt endings in one physical
    # page. Use different in-page positions at the three lengths.
    end = (320, 384, 448)[SIZES.index(size)]
    return ((size - end - 64) // 576) * 576 + end


def design(size):
    rng = random.Random(f"new-endings-{TRIAL}-{size}")
    offsets = [i * 4 + rng.randrange(4) for i in range(REVISIONS)]
    rng.shuffle(offsets)
    tickets = rng.sample(range(100000, 1000000), REVISIONS + 1)
    return [
        (0, str(tickets[0])),
        *[(k, str(v)) for k, v in zip(offsets, tickets[1:], strict=True)],
    ]


def tasks(size, lines, padding):
    n = target(size)
    text, keys = source(f"R{TRIAL}-{n - 64}", lines)
    for revision, (offset, ticket) in enumerate(design(size)):
        doc = version_trial.insert(text, ticket) + " ok" * (padding + offset)
        for sequence, label in enumerate(
            ("willow", "iris", "amber") if revision else ("willow",)
        ):
            key = ticket if label == "iris" else keys[label]
            yield (
                {
                    "case": f"{size}-{revision}-{label}",
                    "kind": "open"
                    if not revision
                    else "change"
                    if not sequence
                    else "follow",
                    "label": label,
                    "salt": f"vary-end-{size}-{TRIAL}",
                    "revision": revision,
                    "size": size,
                    "lines": lines,
                    "padding": padding,
                    "offset": offset,
                },
                doc,
                question(label),
                key,
            )


def fit(cfg, size):
    n = target(size)
    _, _, lines = document(cfg, n - 64, TRIAL)
    _, doc, tail, _ = next(tasks(size, lines, 0))
    padding = n - count(cfg, doc + tail)
    padding -= count(cfg, doc + " ok" * padding + tail) - n
    if not 0 < padding < 128 or count(cfg, doc + " ok" * padding + tail) != n:
        raise ValueError("Cannot reach the intended prompt length")
    pos = count(cfg, doc.split(design(size)[0][1])[0])
    if not n - 512 < pos < n - 128:
        raise ValueError("Unexpected position of changed ticket")
    return lines, padding, pos


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.name):
        raise ValueError("Invalid run name")
    server = read_config(a.name)
    with a.out.open("x") as dest, input_trial.use_blocks():
        for size in SIZES:
            lines, padding, pos = fit(server[0], size)
            for info, doc, tail, answer in tasks(size, lines, padding):
                start = time.perf_counter()
                suffix = suffix_length(server[0], tail)
                elapsed = (time.perf_counter() - start) * 1000
                if not suffix:
                    raise ValueError("Missing suffix count")
                row = run_one(
                    server,
                    info.pop("case"),
                    messages(doc + tail),
                    751,
                    24,
                    0,
                    answer,
                    4,
                    tail_tokens=suffix,
                    hint_ms=round(elapsed, 4),
                    position=pos,
                    **info,
                )
                print(json.dumps(row, separators=(",", ":")), file=dest, flush=True)
                if (
                    row["label"] == "willow"
                    and row["input_tokens"] != target(size) + row["offset"]
                ):
                    raise ValueError("Unexpected prompt length")
                if row["kind"] == "change" and row["reused"] > pos:
                    raise ValueError("Reuse crossed the inserted ticket")


if __name__ == "__main__":
    main()
