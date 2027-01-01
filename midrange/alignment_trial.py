"""Two new log chats with specified remainders at the ends of their prompts."""

import argparse
import json
import os
import re
import signal
from pathlib import Path

import growing_tokens
import pair_trial
import recall
from probe import logs as records
from workload import question, read_config

SEEDS = (743121, 743122)
# Each order has one test of each vulnerable remainder, two neighbors, a
# multiple of 64, the last token before a multiple, and one interior control.
OFFSETS = {"A": (0, 1, 4, 2, 5, 3, 63, 32), "B": (3, 5, 2, 32, 1, 4, 0, 63)}
PADDING = Path(__file__).with_name("alignment.json")
LIMIT = 24


def logs(block=0):
    if block:
        raise ValueError(block)
    return {
        label: recall.archive(65536, seed)
        for label, seed in zip("AB", SEEDS, strict=True)
    }


def target(label, step):
    if step == 0:
        return 0
    return 68800 + 192 * (step - 1) + (OFFSETS[label][step - 1] if step <= 8 else 17)


def inquiry(label, step, padding):
    if step == 0:
        return question("willow").strip()
    extra = ""
    if step == 1:
        extra = (
            "Additional records. "
            + " ".join(line.strip() for line in records("supplement-" + label, 106))
            + " "
        )
    return (
        extra
        + "Validation results."
        + " ok" * padding
        + ". "
        + question(recall.LABELS[step - 1]).strip()
    )


def plan(block=0, layout=None):
    if layout is None:
        layout = json.loads(PADDING.read_text())
    documents = logs(block)
    for step in range(10):
        name = "willow" if not step else recall.LABELS[step - 1]
        for label in "AB":
            n = layout[label][step]
            if type(n) is not int or not (0 <= n <= 768) or (step == 0 and n):
                raise ValueError("Bad token padding")
            prompt = inquiry(label, step, n)
            yield (
                label,
                step,
                "ticket" if step else "open",
                False,
                prompt,
                documents[label][1][name],
            )


def fit(cfg):
    """Measure padding once, without generating any answers on the server."""
    layout = {"A": [0] * 10, "B": [0] * 10}
    turns = {"A": [], "B": []}
    files = logs()
    for label, step, _, _, prompt, expected in plan(layout=layout):
        history = turns[label]
        msg = {"role": "user", "content": prompt}
        if not step:
            msg["content"] = files[label][0] + prompt
        else:
            size = target(label, step)
            # One flag separates the two periods in every fitted prompt.
            msg["content"] = inquiry(label, step, 1)
            count = 1 + size - len(growing_tokens.encode(cfg, [*history, msg]))
            if not 0 <= count <= 768:
                raise ValueError((label, step, count))
            msg["content"] = inquiry(label, step, count)
            actual = len(growing_tokens.encode(cfg, [*history, msg]))
            if actual != size:
                raise ValueError((label, step, count, actual, size))
            layout[label][step] = count
        history.extend((msg, {"role": "assistant", "content": expected}))
    return layout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.name):
        parser.error("Choose a local run name")
    if args.fit:
        print(json.dumps(fit(read_config(args.name)[0]), indent=2))
    else:
        if os.environ.get("RAKE_COOL_GAPS") != "1":
            parser.error("Use the foreground research supervisor")
        pair_trial.files, pair_trial.plan, pair_trial.LIMIT = logs, plan, LIMIT
        signal.signal(signal.SIGALRM, pair_trial.history_trial.timeout)
        pair_trial.run(args.name, 1, 0)
