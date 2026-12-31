"""Change and undo a Python default in each of three interleaved archives."""

import argparse
import json
import re
import time
from pathlib import Path

import input_trial
import source_trials
import switch_trial
from workload import SIZES, messages, read_config, run_one, suffix_length

POLICIES = ("two", "anchors", "one")


def schedule(files, policies=("two", "one")):
    # A complete visit to all three first, then the three edits and three undos.
    # The code and questions match the late-change triplets of the source trial.
    tasks = {n: list(source_trials.cases(n, files))[:3] for n in SIZES}
    for policy in policies:
        for visit in range(3):
            for i, size in enumerate(SIZES):
                step = 1 + 3 * visit + i
                label, phase, body, suffix, expected, _ = tasks[size][visit]
                yield (
                    {
                        "case": f"project-{policy}-{step}",
                        "size": size,
                        "scenario": "project",
                        "document": "ABC"[i],
                        "kind": label,
                        "phase": phase,
                        "visit": visit + 1,
                        "step": step,
                        "policy": policy,
                        "salt": "python-rotation-" + policy,
                    },
                    body,
                    suffix,
                    expected,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--anchors", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    policies = POLICIES if args.anchors else ("two", "one")
    if args.reverse:
        policies = policies[::-1]
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    files = (
        json.loads(args.source.read_text()) if args.source else source_trials.collect()
    )
    server = read_config(args.name)
    with args.out.open("x") as out, input_trial.use_blocks():
        for info, body, suffix, expected in schedule(files, policies):
            start = time.perf_counter()
            tokens = suffix_length(server[0], suffix)
            elapsed = (time.perf_counter() - start) * 1000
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
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
