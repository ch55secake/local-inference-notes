"""Repeat the two-65K terminal comparison with new files and the usual setting first."""

import pair_large
import pair_long
import recall

LIMIT = pair_large.LIMIT
SEEDS = (719235, 719236)


def files(block):
    if block != 0:
        raise ValueError("One block per worker")
    return {
        key: recall.archive(65536, seed) for key, seed in zip("AB", SEEDS, strict=True)
    }


def plan(block):
    docs = files(block)
    for key, step, kind, reset, prompt, _ in pair_large.plan(block):
        answer = None
        if kind != "write":
            label = "willow" if not step else recall.LABELS[step - 1]
            answer = docs[key][1][label]
        yield key, step, kind, reset, prompt, answer


if __name__ == "__main__":
    pair_long.files = files
    pair_long.plan = plan
    pair_long.main()
