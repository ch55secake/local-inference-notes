"""Compare widths after separating the edit and leaving verification enabled."""

import argparse
import json
import re
import time
from pathlib import Path

import boundary
import confirm
from source_trials import archive, cases, collect
from target import arrange
from workload import document, messages, read_config, run_one, suffix_length

EDIT_SIZES = (32768, 65536)
WIDTHS = (4, 6, 7, 8)
REVERSED = "second-writing-order"


def edits(size, files):
    base = archive(size, files) + "\n\n"
    _, _, doc, suffix, answer, _ = next(cases(size, files))
    yield "load", messages(doc + suffix), suffix, 751, 24, 0, answer, 4
    for i, (key, prompt, answer, seed) in enumerate(boundary.second()):
        turns, suffix = arrange(base, prompt, "separate")
        # A Williams design balances ordinal positions and first-order effects.
        offset = (i + EDIT_SIZES.index(size)) % 4
        for j in (0, 1, 3, 2):
            k = WIDTHS[(offset + j) % 4]
            yield key, turns, suffix, seed, 768, 0, answer, k


def writing(size, base, keys, *, reverse=False):
    for i, (key, suffix, seed, limit, temp, correct) in enumerate(
        confirm.cases(size, base, keys)
    ):
        if correct is not None:
            widths = (4,)
        else:
            order = (i - 3) // 2 + confirm.SIZES.index(size) + int(temp > 0)
            widths = (4, 3) if order % 2 == 0 else (3, 4)
            if reverse:
                widths = widths[::-1]
        for k in widths:
            yield key, messages(base + suffix), suffix, seed, limit, temp, correct, k


def run(server, destination, n, plan, lines=0, **metadata):
    for key, turns, hint, seed, limit, temp, answer, k in plan:
        t = time.perf_counter()
        tokens = suffix_length(server[0], hint)
        elapsed = 1000 * (time.perf_counter() - t)
        if not tokens:
            raise ValueError("Missing suffix count")
        row = run_one(
            server,
            f"{n}-{key}-{temp}-{k}",
            turns,
            seed,
            limit,
            temp,
            answer,
            k,
            kind=key,
            size=n,
            lines=lines,
            tail_tokens=tokens,
            hint_ms=round(elapsed, 4),
            **metadata,
        )
        print(json.dumps(row, separators=(",", ":")), file=destination, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("task", choices=("writing", "edits", "reverse"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid run name")
    server = read_config(args.name)
    with args.out.open("x") as out:
        if args.task == "edits":
            files = json.loads(args.source.read_text()) if args.source else collect()
            for size in EDIT_SIZES:
                run(server, out, size, edits(size, files))
        else:
            for size in confirm.SIZES:
                base, keys, lines = document(server[0], size, confirm.TRIAL)
                reverse = args.task == "reverse"
                plan = writing(size, base, keys, reverse=reverse)
                run(
                    server,
                    out,
                    size,
                    plan,
                    lines,
                    **({"salt": REVERSED} if reverse else {}),
                )


if __name__ == "__main__":
    main()
