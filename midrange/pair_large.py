"""Replace the shorter log in the long terminal comparison with a second 65K log."""

import pair_long
import recall
from workload import question

LIMIT = pair_long.LIMIT


def files(block):
    if block != 0:
        raise ValueError("One pair per worker")
    return {
        "A": recall.archive(65536, pair_long.SEED + 1),
        "B": recall.archive(65536, pair_long.SEED),
    }


def plan(block):
    docs = files(block)
    for key, (_, tickets) in docs.items():
        yield key, 0, "open", False, question("willow").strip(), tickets["willow"]
    for i, _, slot, _ in pair_long.turn_trial.design(65536):
        if i < 0:
            continue
        label = recall.LABELS[i]
        key = list(docs)[slot]
        yield key, i + 1, "write", True, pair_long.turn_trial.QUESTIONS[i][1], None
        yield key, i + 1, "ticket", False, question(label).strip(), docs[key][1][label]


if __name__ == "__main__":
    # Reuse the same command, timing and history code as the mixed-size trial.
    pair_long.files = files
    pair_long.plan = plan
    pair_long.main()
