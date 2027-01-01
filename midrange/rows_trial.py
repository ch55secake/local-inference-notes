"""Paired, independent opens to test unused output rows of the MTP layer."""

import argparse
import json
import re
import time
from pathlib import Path

import input_trial
import last_rows
from workload import (
    SIZES,
    document,
    messages,
    question,
    read_config,
    run_one,
    suffix_length,
)

TRIAL = 841060
SEED = 781
AUDIT = 8256


def assignments():
    """Audit once, then balance both orders twice at each of three lengths."""
    yield 0, AUDIT, ("audit",)
    for rep in range(4):
        for j in range(3):
            n = SIZES[(j + rep) % 3]
            order = ("full", "tail")
            if (rep + SIZES.index(n)) % 2:
                order = order[::-1]
            yield 1 + 3 * rep + j, n, order


def plan():
    serial = 0
    for block, size, arms in assignments():
        for order, mode in enumerate(arms):
            salt = f"rows-{block}-{order}"
            for name, label in (("open", "willow"), ("follow", "harbour")):
                serial += 1
                yield {
                    "case": f"{block}-{size}-{mode}-{name}",
                    "kind": name,
                    "size": size,
                    "trial": TRIAL + block,
                    "serial": serial,
                    "block": block,
                    "variant": mode,
                    "order": order,
                    "salt": salt,
                    "label": label,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        raise ValueError("Invalid endpoint name")
    server = read_config(args.name)
    control = Path.cwd() / last_rows.ACTION
    if control.exists() or control.is_symlink():
        raise FileExistsError("Use a fresh worker for the MTP test")
    previous = None
    with args.out.open("x") as out, input_trial.use_blocks():
        try:
            for item in plan():
                if previous != item["block"]:
                    text, keys, lines = document(server[0], item["size"], item["trial"])
                    previous = item["block"]
                label = item["label"]
                mode = item["variant"]
                last_rows.select(Path.cwd(), item["serial"], mode)
                suffix = question(label)
                start = time.perf_counter()
                tail = suffix_length(server[0], suffix)
                elapsed = (time.perf_counter() - start) * 1000
                row = run_one(
                    server,
                    item.pop("case"),
                    messages(text + suffix),
                    SEED,
                    24,
                    0,
                    keys[label],
                    4,
                    lines=lines,
                    tail_tokens=tail,
                    hint_ms=round(elapsed, 5),
                    **item,
                )
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
                if item["kind"] == "open" and (
                    row["reused"] or row["input_tokens"] != item["size"]
                ):
                    raise ValueError("The first prompt must be a fresh read")
                print(
                    row["case"],
                    row["reused"],
                    round(row["prefill_ms"], 2),
                    row["correct"],
                    flush=True,
                )
        finally:
            control.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
