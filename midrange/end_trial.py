"""Compare page and sub-page checkpoints on fresh files with known endings."""

import argparse
import itertools
import json
import re
import time
from contextlib import contextmanager

import input_trial
import probe
from workload import (
    SIZES,
    document,
    messages,
    question,
    read_config,
    run_one,
    suffix_length,
)

ARMS = ("page", "state", "both")
LABELS = ("willow", "amber", "harbour")
TRIAL = 752193


def design():
    """One observation per treatment at each position, plus three controls.

    A 12-token overhang puts the last ordinary checkpoint in the question.
    With 48 tokens the last checkpoint is already inside the file. Cycle all
    six server orders twice, balancing each treatment over the full trial.
    """
    offsets = ((7, 1, 4, 5), (3, 8, 0, 2), (5, 2, 6, 7))
    orders = list(itertools.permutations(ARMS))
    for j, (size, picks) in enumerate(zip(SIZES, offsets, strict=True)):
        page = (size - 200) // 576 * 576
        for i, offset in enumerate(picks):
            num = 4 * j + i
            active = i != 3
            n = page + 64 * (1 + offset) + (12 if active else 48)
            yield num, size, active, offset, n, orders[num % 6]


@contextmanager
def setting(arm):
    """Expose a switch for the experiment. Every arm uses CPU text reuse."""
    with input_trial.use_blocks():
        send = probe.request

        def submit(*args, params, **kwargs):
            params = {
                **params,
                "vllm_xargs": {**params["vllm_xargs"], "rake_boundary": arm},
            }
            return send(*args, params=params, **kwargs)

        probe.request = submit
        try:
            yield
        finally:
            probe.request = send


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out")
    a = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", a.name):
        raise ValueError("Invalid run name")
    server = read_config(a.name)
    with open(a.out, "x") as dest:
        for num, size, active, offset, n, arms in design():
            doc, keys, lines = document(server[0], n, TRIAL + num)
            for arm in arms:
                salt = f"file-end-{num}-{arm}"
                for label in LABELS:
                    tail = question(label)
                    t = time.perf_counter()
                    count = suffix_length(server[0], tail)
                    elapsed = (time.perf_counter() - t) * 1000
                    if not count:
                        raise ValueError("Missing suffix count")
                    with setting(arm):
                        row = run_one(
                            server,
                            f"{num}-{arm}-{label}",
                            messages(doc + tail),
                            751,
                            24,
                            0,
                            keys[label],
                            4,
                            file=num,
                            size=size,
                            kind=label,
                            mode=arm,
                            lines=lines,
                            eligible=active,
                            offset=offset,
                            salt=salt,
                            tail_tokens=count,
                            hint_ms=round(elapsed, 4),
                        )
                    if label == "willow" and (
                        row["input_tokens"] != n or row["reused"]
                    ):
                        raise RuntimeError("Unexpected initial length or reuse")
                    print(json.dumps(row, separators=(",", ":")), file=dest, flush=True)


if __name__ == "__main__":
    main()
