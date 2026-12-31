"""Ask a second question after a real generated answer on a long prompt."""

import argparse
import itertools
import json
import random
import re
import time
from pathlib import Path

import input_trial
import recall
from workload import SIZES, messages, question, read_config, run_one, suffix_length

TRIAL = 473219
EMPTY = "<think>\n\n</think>\n\n"
METHODS = ("normal", "retain")
QUESTIONS = (
    (
        "summary",
        "Write a short summary of the layout of this log for the next engineer. Use about 70 words.",
    ),
    (
        "manual",
        "Explain what a release ticket is and how to look one up in this file. Write a short guide of about 150 words for an intern.",
    ),
    (
        "code",
        "Return a Python function that extracts the labelled release tickets from this text. Explain its assumptions and include a short example.",
    ),
    (
        "review",
        "Give a detailed review of this log format as a data engineer. Cover readability, parsing, duplication, validation and compatibility. Aim for 350 words.",
    ),
    (
        "tests",
        "Write a Python module that reads these records line by line, builds a ticket index and detects duplicates. Include five unit tests in the same response.",
    ),
    (
        "handoff",
        "Write a handover guide about maintaining this sort of log. Include examples, a verification checklist and a troubleshooting section. Aim for 500 words.",
    ),
    (
        "migration",
        "Propose a migration from this log format to JSON Lines. Include an example schema, import code in Python, three examples, validation and a rollback plan. Aim for 700 words.",
    ),
    (
        "design",
        "Write a detailed engineering design for a local, searchable release archive based on these logs. Cover import, updates, storage, lookup, error reporting and tests in about 900 words.",
    ),
)


def continuation(reply, keep):
    if not reply.strip() or "<think>" in reply or "</think>" in reply:
        raise ValueError("Expected a plain visible answer")
    turn = {"role": "assistant", "content": reply}
    if keep:
        # Only the empty, fixed generation header from non-thinking mode.
        turn.update(content=EMPTY + reply, reasoning="")
    return turn


def design(size):
    states = list(itertools.product((0, 1), repeat=2)) * 2
    random.Random(TRIAL + size).shuffle(states)
    for slot in range(2):
        yield -1, slot, slot, METHODS[slot]
    for i, (slot, method) in enumerate(states):
        for order in (0, 1):
            yield i, order, slot ^ order, METHODS[method ^ order]


def header(size, i, order, slot, method):
    topic = "load" if i < 0 else QUESTIONS[i][0]
    return {
        "size": size,
        "topic": topic,
        "slot": slot,
        "position": order,
        "salt": f"turn-{size}-{slot}",
        "mode": method,
    }


def steps(size, document, keys):
    for i, order, slot, method in design(size):
        common = header(size, i, order, slot, method)
        suffix = question("willow").strip() if i < 0 else QUESTIONS[i][1]
        turns = messages(document + suffix)
        key = f"{size}-{common['topic']}-{method}"
        row = yield (
            key,
            turns,
            suffix,
            keys["willow"] if i < 0 else None,
            24 if i < 0 else 1536,
            {"kind": "load" if i < 0 else "write", **common},
        )
        if i < 0:
            continue
        label = recall.LABELS[i]
        follow = turns + [
            continuation(row["reply"], method == "retain"),
            {"role": "user", "content": question(label).strip()},
        ]
        yield (
            key + "-next",
            follow,
            "",
            keys[label],
            24,
            {"kind": "follow", "label": label, **common},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    server = read_config(args.name)
    with args.out.open("x") as out, input_trial.use_blocks():
        for size in SIZES:
            seq = steps(size, *recall.archive(size, TRIAL))
            row = None
            while True:
                try:
                    case, turns, hint, expected, limit, meta = seq.send(row)
                except StopIteration:
                    break
                tail = 0
                elapsed = 0
                if hint:
                    start = time.perf_counter()
                    tail = suffix_length(server[0], hint)
                    elapsed = (time.perf_counter() - start) * 1000
                    if not tail:
                        raise ValueError("Missing question length")
                row = run_one(
                    server,
                    case,
                    turns,
                    731,
                    limit,
                    0,
                    expected,
                    4,
                    **(
                        {"tail_tokens": tail, "hint_ms": round(elapsed, 4)}
                        if hint
                        else {}
                    ),
                    **meta,
                )
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
