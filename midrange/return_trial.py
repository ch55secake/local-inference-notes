"""Do both 65K conversations still work on the next switch?"""

import argparse
import os
import re
import signal

import growing_trial
import pair_trial
from workload import question

LIMIT = growing_trial.LIMIT
logs = growing_trial.logs
# Never queried during the original session. Alternate on every return.
EXTRA = ("amber", "rowan", "harbour")


def plan(block=0):
    yield from growing_trial.plan(block)
    documents = logs(block)
    for i, label in enumerate(EXTRA, 9):
        for chat in "AB":
            yield (
                chat,
                i,
                "ticket",
                False,
                question(label).strip(),
                documents[chat][1][label],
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
    pair_trial.files, pair_trial.plan, pair_trial.LIMIT = logs, plan, LIMIT
    signal.signal(signal.SIGALRM, pair_trial.history_trial.timeout)
    pair_trial.run(args.name, 1, 0)


if __name__ == "__main__":
    main()
