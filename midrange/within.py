"""Compare stock and ordered copy plans within one loaded vLLM worker."""

import argparse
import json
import random
import re
from pathlib import Path

from copy_toggle import COUNTERS, control
from input_trial import use_blocks
from workload import (
    REFERENCE,
    SIZES,
    SUFFIX,
    count,
    document,
    messages,
    question,
    read_config,
    run_one,
)

TRIAL = 851312
PAIRS = 12


def length(size):
    return ((size + 576) // 1152) * 1152 + 32


def design(size):
    # Preheat both lengths and both planner paths outside the timed sample.
    for offset in (0, 64):
        for ordered in (False, True):
            yield -1, offset, int(ordered), ordered
    rng = random.Random(TRIAL + size)
    start = {}
    for offset in (0, 64):
        start[offset] = [True, False] * (PAIRS // 2)
        rng.shuffle(start[offset])
    for trial in range(PAIRS):
        for offset in rng.sample([0, 64], k=2):
            first = start[offset][trial]
            for i, ordered in enumerate((first, not first)):
                yield trial, offset, i, ordered


def description(size, trial, offset, slot, ordered):
    return {
        "size": size,
        "kind": "partial" if offset else "aligned",
        "slot": slot,
        "offset": offset,
        "trial": trial,
        "ordered": ordered,
        "salt": f"within-{size}",
    }


def copy_order(size):
    yield -1, 0, 4
    yield -1, 1, 7
    orders = [4, 7] * 3
    random.Random(TRIAL + 1 + size).shuffle(orders)
    for trial, first in enumerate(orders):
        yield trial, 0, first
        yield trial, 1, 11 - first


def repeat_copy(server, shared, out, size, doc, lines, original):
    """Keep the ordered planner and single log fixed across proposal counts."""
    for trial, slot, drafts in copy_order(size):
        COUNTERS.pack_into(shared, 0, 1, 0, 0, 0, 0)
        row = run_one(
            server,
            f"{size}-repeat-{trial}-{slot}",
            messages(doc + SUFFIX),
            11438,
            256,
            0,
            REFERENCE,
            drafts,
            kind="copy",
            size=size,
            trial=trial,
            slot=slot,
            salt=f"within-{size}",
            lines=lines,
            base_sha256=original,
        )
        mode, views, runs, payload, active = COUNTERS.unpack_from(shared)
        if mode != 1 or active != views:
            raise RuntimeError("Expected ordered copies throughout")
        row.update(views=views, runs=runs, payload=payload, ordered_views=active)
        print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.name):
        p.error("Invalid service name")
    if not Path(".copy-test.bin").is_file():
        p.error("Run inside the active within or within8 test service")
    server = read_config(a.name)
    with (
        control(Path.cwd()) as shared,
        a.out.open("x") as dest,
        a.out.with_name("recopy.trace").open("x") as more,
        use_blocks(),
    ):
        for size in SIZES:
            n = length(size)
            doc, keys, lines = document(server[0], n, TRIAL)
            prompts = {d: doc + " ok" * d + question("willow") for d in (0, 64)}
            if count(server[0], prompts[64]) != n + 64:
                raise RuntimeError("Unexpected padding length")
            for trial, offset, slot, ordered in design(size):
                case = f"{size}-{trial}-{offset}-{slot}"
                options = description(size, trial, offset, slot, ordered)
                COUNTERS.pack_into(shared, 0, ordered, 0, 0, 0, 0)
                row = run_one(
                    server,
                    case,
                    messages(prompts[offset]),
                    751,
                    24,
                    0,
                    keys["willow"],
                    4,
                    lines=lines,
                    **options,
                )
                mode, views, runs, payload, active = COUNTERS.unpack_from(shared)
                if mode != ordered or active != views * mode:
                    raise RuntimeError("The planner changed mid-request")
                if trial == -1 and offset == 0 and slot == 0:
                    original = row["sha256"]
                row.update(
                    views=views, runs=runs, payload=payload, ordered_views=active
                )
                print(json.dumps(row, separators=(",", ":")), file=dest, flush=True)
                print(
                    case,
                    "ordered" if ordered else "stock",
                    row["reused"],
                    "views",
                    views,
                    "runs",
                    runs,
                    "prefill",
                    round(row["prefill_ms"], 1),
                    "first",
                    round(row["visible_ms"], 1),
                    row["correct"],
                    flush=True,
                )
            repeat_copy(server, shared, more, size, doc, lines, original)


if __name__ == "__main__":
    main()
