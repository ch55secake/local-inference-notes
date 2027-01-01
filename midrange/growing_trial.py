"""Alternate two long terminal histories without resetting either conversation."""

import argparse
import os
import re
import signal

import pair_trial
import recall
import turn_trial
from workload import question

LIMIT = 896
SEEDS = (561430, 561431)


def logs(block=0):
    if block:
        raise ValueError("One pair per server")
    return {
        label: recall.archive(65536, seed)
        for label, seed in zip("AB", SEEDS, strict=True)
    }


def plan(block=0):
    documents = logs(block)
    for label, (_, tickets) in documents.items():
        yield label, 0, "open", False, question("willow").strip(), tickets["willow"]
    for i, _, slot, _ in turn_trial.design(65536):
        if i < 0:
            continue
        label = "AB"[slot]
        name = recall.LABELS[i]
        yield label, i + 1, "write", False, turn_trial.QUESTIONS[i][1], None
        yield (
            label,
            i + 1,
            "ticket",
            False,
            question(name).strip(),
            documents[label][1][name],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    if (
        not re.fullmatch("[a-zA-Z0-9_-]+", args.name)
        or os.getenv("RAKE_COOL_GAPS") != "1"
    ):
        parser.error("Use the foreground research supervisor")
    # Run the existing terminal driver with an unbroken sequence and --keep-file.
    pair_trial.files, pair_trial.plan, pair_trial.LIMIT = logs, plan, LIMIT
    signal.signal(signal.SIGALRM, pair_trial.history_trial.timeout)
    pair_trial.run(args.name, 1, 0)


if __name__ == "__main__":
    main()
