"""An additional terminal block with a new log pair and a 1,536-token limit."""

import argparse
import os
import re
import signal

import pair_trial
import recall
import turn_trial
from workload import question

LIMIT = 1536
SEED = 718225


def files(block):
    if block != 0:
        raise ValueError("One additional block per launch")
    return {size: recall.archive(size, SEED) for size in (49152, 65536)}


def plan(block):
    docs = files(block)
    for size, (_, keys) in docs.items():
        yield size, 0, "open", False, question("willow").strip(), keys["willow"]
    # Use the same order of sessions as the 65K HTTP comparison. The files
    # differ here, and the client always uses its ordinary history template.
    for i, _, slot, _ in turn_trial.design(65536):
        if i < 0:
            continue
        size = list(docs)[slot]
        key = recall.LABELS[i]
        yield size, i + 1, "write", True, turn_trial.QUESTIONS[i][1], None
        yield size, i + 1, "ticket", False, question(key).strip(), docs[size][1][key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--replica", type=int, required=True, choices=(0, 1))
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not all(
        os.environ.get(k) == "1" for k in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("Use a supervised private worker")
    # Reuse the frozen timing code. These settings are local to this process.
    pair_trial.files = files
    pair_trial.plan = plan
    pair_trial.LIMIT = LIMIT
    signal.signal(signal.SIGALRM, pair_trial.history_trial.timeout)
    pair_trial.run(args.name, args.replica, 0)


if __name__ == "__main__":
    main()
