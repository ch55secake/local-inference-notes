"""Does separating the last user message also help factual questions?"""

import argparse
import json
import random
import re
import time
from pathlib import Path

import target
from workload import question, read_config, run_one, suffix_length

SIZES = (32768, 65536)
LABELS = (
    "juniper",
    "birch",
    "cedar",
    "laurel",
    "ash",
    "elm",
    "oak",
    "hazel",
    "olive",
    "pine",
    "rowan",
    "spruce",
    "larch",
    "yew",
)
TRIALS = (905349, 905350)


def archive(size, trial):
    from probe import source

    # Match the row counts of the original log generator, without seeking an
    # exact token boundary. The first and last original tickets stay in place.
    count = {32768: 1128, 49152: 1694, 65536: 2260}[size]
    doc, keys = source(f"Q{trial}-{size}", count)
    parts = doc.splitlines(keepends=True)
    jobs = [
        i
        for i, x in enumerate(parts)
        if x.startswith("Job ") and "Release label" not in x
    ]
    rng = random.Random(f"positions-{trial}-{size}")
    labels = list(LABELS)
    rng.shuffle(labels)
    for i, name in enumerate(labels):
        j = rng.randrange(
            len(jobs) * i // len(labels), len(jobs) * (i + 1) // len(labels)
        )
        while True:
            number = str(rng.randrange(100000, 1000000))
            if number not in doc and number not in keys.values():
                break
        parts[jobs[j]] = (
            f"Release label {name} has the six-digit ticket number {number}.\n"
        )
        keys[name] = number
    return "".join(parts) + "\n\n", keys


def cases():
    for j, trial in enumerate(TRIALS):
        for l, size in enumerate(SIZES if j == 0 else SIZES[::-1]):
            text, keys = archive(size, trial)
            labels = sorted(set(keys) - {"willow"})
            random.Random(f"order-{trial}-{size}").shuffle(labels)
            for i, name in enumerate(["willow", *labels]):
                order = (
                    ("plain", "separate") if (i + j + l) % 2 else ("separate", "plain")
                )
                for layout in order if i else ("plain",):
                    turns, hint = target.arrange(text, question(name).strip(), layout)
                    yield trial, size, i, name, layout, turns, hint, keys[name]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint name")
    server = read_config(args.name)
    with args.out.open("x") as dest:
        for trial, size, i, name, layout, turns, hint, answer in cases():
            start = time.perf_counter()
            n = suffix_length(server[0], hint)
            elapsed = 1000 * (time.perf_counter() - start)
            if not n:
                raise RuntimeError("Missing suffix length")
            row = run_one(
                server,
                f"{trial}-{size}-{name}-{layout}",
                turns,
                751,
                24,
                0,
                answer,
                4,
                trial=trial,
                size=size,
                index=i,
                kind=name,
                layout=layout,
                tail_tokens=n,
                hint_ms=round(elapsed, 4),
            )
            print(json.dumps(row, separators=(",", ":")), file=dest, flush=True)


if __name__ == "__main__":
    main()
