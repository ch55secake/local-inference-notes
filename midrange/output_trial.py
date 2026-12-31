"""Measure whole functions against exact, locally reconstructed suggestions."""

import argparse
import json
import re
import time
from pathlib import Path

import fragments
import patches
import target
from source_trials import archive, cases, collect
from workload import messages, read_config, run_one, suffix_length

HERE = Path(__file__).resolve().parent
SIZES = (32768, 65536)
MODES = ("whole", "fragments")


def tasks(group):
    if group == "examples":
        f = HERE.parent / "lookup/tasks.json"
        if not f.is_file():
            f = HERE / "tasks.json"
        for i, item in enumerate(json.loads(f.read_text())):
            yield (
                item["name"],
                item["source"],
                item["instruction"],
                item["expected"],
                220850 + i,
            )
    elif group == "transfer":
        for j, tag in enumerate(("patches", "updates")):
            f = HERE.parent / f"rtx3060/qwen35/stride/{tag}.json"
            if not f.is_file():
                f = HERE / f"{tag}.json"
            for i, (name, instruction, function, pairs) in enumerate(
                json.loads(f.read_text())
            ):
                answer = function
                for old, new in pairs:
                    if old not in answer:
                        raise ValueError(name)
                    answer = answer.replace(old, new)
                yield name, function, instruction, answer, 102391 + 12 * j + i
    else:
        raise ValueError(group)


def plan(group, files):
    for rank, size in enumerate(SIZES):
        base = archive(size, files) + "\n\n"
        _, _, doc, suffix, answer, _ = next(cases(size, files))
        yield size, 0, "load", "load", messages(doc + suffix), suffix, "", answer, 751
        for idx, (name, function, instruction, answer, seed) in enumerate(
            tasks(group), 1
        ):
            offset = (idx - 1 + rank) % 2
            for mode in MODES[offset:] + MODES[:offset]:
                text = function.strip("\r\n") + "\n\n" + instruction.strip()
                text += patches.SUFFIX if mode == "whole" else fragments.FORMAT
                turns, hint = target.arrange(base, text, "separate")
                yield size, idx, name, mode, turns, hint, function, answer, seed


def grade(function, mode, answer, reply, reason):
    method = target.function_only if mode == "whole" else fragments.reconstruct
    try:
        suggestion = method(function, reply, reason)
    except ValueError as exc:
        return False, str(exc)
    return suggestion == answer.strip(), ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("group", choices=("examples", "transfer"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid run name")
    server = read_config(args.name)
    files = json.loads(args.source.read_text()) if args.source else collect()
    with args.out.open("x") as dest:
        for size, idx, name, mode, turns, hint, function, answer, seed in plan(
            args.group, files
        ):
            t = time.perf_counter()
            length = suffix_length(server[0], hint)
            elapsed = (time.perf_counter() - t) * 1000
            if not length:
                raise RuntimeError("Missing suffix length")
            load = mode == "load"
            row = run_one(
                server,
                f"{size}-{idx}-{name}-{mode}",
                turns,
                seed,
                24 if load else 768,
                0,
                answer if load else None,
                4 if load else 6,
                kind=name,
                index=idx,
                size=size,
                mode=mode,
                tail_tokens=length,
                hint_ms=round(elapsed, 4),
            )
            if not load:
                t = time.perf_counter()
                passed, error = grade(
                    function, mode, answer, row["reply"], row["finish"]
                )
                row["post_ms"] = round(1000 * (time.perf_counter() - t), 6)
                row["exact"] = passed
                row["rejection"] = error
            print(json.dumps(row, separators=(",", ":")), file=dest, flush=True)


if __name__ == "__main__":
    main()
