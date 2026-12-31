"""Ask two questions about identifiers in the model's own first response."""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from statistics import median

import input_trial
import recall
import turn_trial
from workload import messages, read_config, run_one, suffix_length

SIZE = 65536
TASKS = (
    "parse a deployment record and extract the component and ticket",
    "read a log stream, reporting the first line number for each ticket",
    "check a sequence of ticket numbers for duplicates and invalid lengths",
    "summarise how many records occur for each component in a log file",
    "compare the release tickets of two archives and report changes",
    "index the ticket records in a directory of text files",
    "convert deployment records to JSON Lines, preserving their order",
    "look up each component's newest ticket in an input log",
)
REQUEST = (
    "Write a Python function to {}. Choose descriptive names. The function "
    "should take at least one argument. Include a docstring, input validation "
    "and four small unit tests, all in a single Python code block. Define "
    "the function before writing the tests."
)
ASK = (
    (
        "What did you call the first function you defined in your code? "
        "Return only the Python identifier, without backticks."
    ),
    (
        "What was the name of that function's first parameter? "
        "Return only the Python identifier, without backticks."
    ),
)
DEFINITION = re.compile(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+([a-zA-Z_]\w*)[ \t]*\(")


def identifiers(text):
    """Read the first declaration, including if generation ended inside a test."""
    found = DEFINITION.search(text)
    if not found:
        return None, None
    argument = re.match(r"\s*\*{0,2}([a-zA-Z_]\w*)", text[found.end() :])
    return found[1], argument[1] if argument else None


def steps(open_files=False):
    doc, keys = recall.archive(SIZE, turn_trial.TRIAL)
    if open_files:
        warm = turn_trial.steps(SIZE, doc, keys)
        for _ in (0, 1):
            yield next(warm)
    for i, order, slot, method in turn_trial.design(SIZE):
        if i < 0:
            continue
        common = {
            "size": SIZE,
            "mode": method,
            "task": i,
            "position": order,
            "slot": slot,
            "salt": f"turn-{SIZE}-{slot}",
        }
        hint = REQUEST.format(TASKS[i])
        initial = messages(doc + hint)
        reply = yield (
            f"code-{i}-{method}",
            initial,
            hint,
            None,
            1280,
            dict(kind="code", **common),
        )
        for kind, question, expected in zip(
            ("name", "argument"), ASK, identifiers(reply["reply"]), strict=True
        ):
            assistant = turn_trial.continuation(reply["reply"], method == "retain")
            initial = [*initial, assistant, {"role": "user", "content": question}]
            reply = yield (
                f"{kind}-{i}-{method}",
                initial,
                "",
                expected,
                32,
                dict(kind=kind, **common),
            )


def validate(rows, require, *, partial=False, prefix=None):
    plan = steps(open_files=not partial)
    previous = None
    require(
        len(rows) == (prefix or (15 if partial else 2 + 6 * len(TASKS))),
        "three-turn conversation count",
    )
    for r in rows:
        case, turns, hint, expected, limit, fields = plan.send(previous)
        require(
            r["case"] == case
            and all(r[k] == v for k, v in fields.items())
            and (r["expected"], r["seed"], r["drafts"], r["temperature"], r["limit"])
            == (expected, 731, 4, 0, limit)
            and r["sha256"]
            == hashlib.sha256(
                json.dumps(turns, ensure_ascii=False).encode()
            ).hexdigest()
            and bool(hint) == ("tail_tokens" in r)
            and SIZE - 2048 < r["input_tokens"] < SIZE + 2304,
            case,
        )
        if expected is None:
            require(r["correct"] is None, case)
        previous = r
    if not partial:
        if prefix is None:
            require(next(plan, None) is None, "missing historical reply")
        require(
            all(r["kind"] == "load" and r["reused"] == 0 for r in rows[:2]),
            "opening the two files",
        )


def pairs(rows, first, total):
    rows = [r for r in rows if r["kind"] != "load"]
    for i in range(len(TASKS)):
        chunk = rows[i * 6 : i * 6 + 6]
        a, b = sorted((chunk[:3], chunk[3:]), key=lambda x: x[0]["mode"])
        for x, y in zip(a, b, strict=True):
            out = {
                "task": i,
                "kind": x["kind"],
                "same_program": int(
                    (a[0]["reply"], a[0]["finish"]) == (b[0]["reply"], b[0]["finish"])
                ),
                "same_answer": int(
                    (x["reply"], x["finish"]) == (y["reply"], y["finish"])
                ),
                "same_reference": int(x["expected"] == y["expected"]),
                "saved_ms": round(first(x) - first(y), 3),
            }
            for r in (x, y):
                for k in (
                    "input_tokens",
                    "reused",
                    "generated",
                    "finish",
                    "expected",
                    "correct",
                ):
                    out[r["mode"] + "_" + k] = r[k]
                out[r["mode"] + "_first_ms"] = round(first(r), 3)
                out[r["mode"] + "_total_s"] = round(total([r]), 6)
            yield out


def summary(samples):
    for kind in ("code", "name", "argument"):
        group = [p for p in samples if p["kind"] == kind]
        result = {
            "kind": kind,
            "pairs": len(group),
            "same_program": sum(x["same_program"] for x in group),
            "same_answer": sum(x["same_answer"] for x in group),
            "wins": sum(x["saved_ms"] > 0 for x in group),
            "more_reuse": sum(x["normal_reused"] < x["retain_reused"] for x in group),
            "saved_ms": round(median(x["saved_ms"] for x in group), 3),
        }
        for mode in ("normal", "retain"):
            result[mode + "_first_ms"] = round(
                median(x[mode + "_first_ms"] for x in group), 3
            )
            result[mode + "_command_s"] = round(
                sum(x[mode + "_total_s"] for x in group), 6
            )
            result[mode + "_stopped"] = sum(
                x[mode + "_finish"] == "stop" for x in group
            )
            if kind != "code":
                result[mode + "_eligible"] = sum(
                    x[mode + "_expected"] is not None for x in group
                )
                result[mode + "_correct"] = sum(
                    bool(x[mode + "_correct"]) for x in group
                )
            else:
                result[mode + "_eligible"] = result[mode + "_correct"] = None
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or not all(
        os.environ.get(key) == "1" for key in ("RAKE_COOL_GAPS", "RAKE_WAIT_FOR_BUILD")
    ):
        p.error("Use the supervised local service.")
    server = read_config(args.name)
    with args.out.open("x") as out, input_trial.use_blocks():
        seq = steps(open_files=True)
        row = None
        while True:
            try:
                case, turns, hint, expected, limit, meta = seq.send(row)
            except StopIteration:
                break
            if hint:
                start = time.perf_counter()
                n = suffix_length(server[0], hint)
                if not n:
                    raise ValueError("Missing suffix length")
                meta.update(
                    tail_tokens=n,
                    hint_ms=round((time.perf_counter() - start) * 1000, 4),
                )
            row = run_one(server, case, turns, 731, limit, 0, expected, 4, **meta)
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
