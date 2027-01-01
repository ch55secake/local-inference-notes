"""Compare warm Python answers with fresh reads, using a shorter prefix as a control."""

import argparse
import ast
import json
import os
import re
from pathlib import Path

import mixed_commands as mixed
import repeat_query

EXTRA = 8


def candidates(archive):
    for part in archive.split("\n=== ")[1:]:
        path, code = part.split(" ===\n", 1)
        for f in ast.parse(code).body:
            if (
                isinstance(f, ast.FunctionDef)
                and len(f.args.args) >= 2
                and (path, f.name) not in mixed.QUERIES
            ):
                yield (path, f.name)


def selection(archives):
    """Take four previous tasks plus eight new functions per size, with no repeats."""
    used = set()
    for band, size in enumerate(mixed.SIZES):
        tasks = list(mixed.QUERIES[4 * band : 4 * (band + 1)])
        options = set(candidates(archives[size])) - used
        ranked = sorted(
            options, key=lambda t: mixed.digest(f"recheck-{size}/{t[0]}/{t[1]}")
        )
        if len(ranked) < EXTRA:
            raise ValueError("Not enough distinct functions")
        tasks += ranked[:EXTRA]
        used.update(tasks)
        yield size, tasks


def plan(archives):
    """Independent salts for each cold command and each warm series."""
    for band, (size, tasks) in enumerate(selection(archives)):

        def item(
            index, group, origin, mode, turn, *, band=band, size=size, tasks=tasks
        ):
            editing = origin == "edit" and not turn
            path, function = tasks[index]
            return {
                "case": f"{group}-{turn}",
                "size": size,
                "opener": origin,
                "mode": mode,
                "group": group,
                "turn": turn,
                "task": 4 * band if editing else index,
                "slot": band,
                "role": "edit" if editing else "query",
                "path": "" if editing else path,
                "subject": "edit" if editing else function,
                "novel": int(index >= 4),
                "raw": False,
                "preload": origin == "preload" and not turn,
                "replay": bool(turn and mode == "aligned"),
            }

        for i in range(len(tasks)):
            yield item(i, f"check-{size}-fresh-{i}", "fresh", "cold", 0)
        for b, origin in enumerate(("edit", "preload")):
            modes = ["normal", "aligned"]
            if (b + band) % 2:
                modes.reverse()
            for mode in modes:
                group = f"check-{size}-{origin}-{mode}"
                yield item(0, group, origin, mode, 0)
                for i in range(len(tasks)):
                    yield item(i, group, origin, mode, i + 1)


def inputs(spec, archive, changes):
    if spec["role"] == "edit":
        return mixed.inputs(spec, archive, changes)
    prompt, want = mixed.ask_parameter(archive, spec["path"], spec["subject"])
    return prompt, None, want


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, choices=mixed.SIZES, required=True)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid server name")
    os.umask(0o077)
    samples = Path("samples")
    paths = {n: samples / f"project-{n}.txt" for n in mixed.SIZES}
    archives = {n: p.read_text(encoding="utf-8") for n, p in paths.items()}
    changes = json.loads((samples / "changes.json").read_bytes())
    with args.out.open("x") as f:
        for row in plan(archives):
            if row["size"] != args.size:
                continue
            archive = archives[args.size]
            payload, edit, expected = inputs(row, archive, changes)
            result = repeat_query.measure(
                args.name, row, paths[args.size], archive, payload, edit
            )
            print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
            answer = repeat_query.score(row, result, expected)
            print(
                row["case"],
                row["subject"],
                answer["input"],
                answer["reused"],
                answer["first_text_ms"],
                answer["exact"],
                flush=True,
            )


if __name__ == "__main__":
    main()
