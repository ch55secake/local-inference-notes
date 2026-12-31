"""Compare equal-budget checkpoint placements on new, interleaved logs."""

import argparse
import json
import random
import re
import time
from pathlib import Path

import input_trial
import switch_trial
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

# Each size gets one early, middle and late change. Each policy goes first
# exactly once. The placement code sees neither the offsets nor the schedule.
SEEDS = (97441, 96884, 89512)
POLICIES = ("two", "anchors", "spread")
BANDS = ((75, 300), (355, 680), (760, 975))


DURING_POLICIES = ("spread", "during")
DURING_SEEDS = (112341, 174381)
# Two fresh triples, each with edits at quarter, half and three-quarter depth.
# C, the last and largest file, changes at three quarters and one half.
DURING_POSITIONS = ((250, 500, 750), (750, 250, 500))


def design(block, during=False):
    if during:
        seed = DURING_SEEDS[block]
        rng = random.Random(seed)
        return [
            (n, seed + i, pos, str(rng.randrange(100000, 1000000)))
            for i, (n, pos) in enumerate(
                zip(SIZES, DURING_POSITIONS[block], strict=True)
            )
        ]
    seed = SEEDS[block]
    rng = random.Random(seed)
    return [
        (
            n,
            seed + i,
            rng.randrange(*BANDS[(i + block) % 3]),
            str(rng.randrange(100000, 1000000)),
        )
        for i, n in enumerate(SIZES)
    ]


def revise(base, offset, ticket):
    if ticket in base or "juniper" in base:
        raise ValueError("Duplicate ticket")
    parts = base.splitlines(keepends=True)
    jobs = [i for i, line in enumerate(parts) if line.startswith("Job ")]
    pos = jobs[(len(jobs) - 1) * offset // 1000]
    before = "".join(parts[:pos])
    line = f"Release label juniper has the six-digit ticket number {ticket}.\n"
    return before + line + "".join(parts[pos + 1 :]), before


def schedule(block, files, during=False):
    assignments = design(block, during)
    policies = DURING_POLICIES if during else POLICIES
    suite = "keep" if during else "shift"
    for policy in policies[block:] + policies[:block]:
        for visit, key in enumerate(("willow", "juniper", "harbour"), 1):
            for index, (size, trial, offset, ticket) in enumerate(assignments):
                base, keys, lines = files[trial]
                edit, before = revise(base, offset, ticket)
                step = (visit - 1) * 3 + index + 1
                yield (
                    {
                        "case": f"{suite}-{block}-{policy}-{step}",
                        "scenario": f"{suite}{block}",
                        "step": step,
                        "document": "ABC"[index],
                        "visit": visit,
                        "kind": key,
                        "size": size,
                        "trial": trial,
                        "lines": lines,
                        "permille": offset,
                        "policy": policy,
                        "salt": f"{suite}-{block}-{policy}",
                    },
                    base if visit == 1 else edit,
                    question(key),
                    ticket if key == "juniper" else keys[key],
                    before,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--block", type=int, required=True, choices=range(len(SEEDS)))
    parser.add_argument(
        "--during",
        action="store_true",
        help="Change the timing of checkpoint refreshes",
    )
    args = parser.parse_args()
    if args.during and args.block >= len(DURING_SEEDS):
        parser.error("Use block 0 or 1 with --during")
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    server = read_config(args.name)
    cfg = server[0]
    files = {
        trial: document(cfg, n, trial)
        for n, trial, _, _ in design(args.block, args.during)
    }
    template = count(cfg, "")
    lengths = {}
    with args.out.open("x") as out, input_trial.use_blocks():
        for info, body, suffix, expected, before in schedule(
            args.block, files, args.during
        ):
            trial = info["trial"]
            if trial not in lengths:
                lengths[trial] = count(cfg, before) - template
            start = time.perf_counter()
            tokens = suffix_length(cfg, suffix)
            elapsed = 1000 * (time.perf_counter() - start)
            with switch_trial.use(info["policy"]):
                row = run_one(
                    server,
                    info.pop("case"),
                    messages(body + suffix),
                    751,
                    24,
                    0,
                    expected,
                    4,
                    **info,
                    prefix=lengths[trial],
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
