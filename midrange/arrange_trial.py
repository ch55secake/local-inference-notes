"""Compare two fixed file orders while editing three known and two other files."""

import argparse
import ast
import json
import os
import re
import tempfile
import time
from pathlib import Path

import mixed_commands as mixed
import pack_context
import repeat_query
import source_trials

ROOT = "rtx3060/qwen35/"
ACTIVE = tuple(ROOT + source_trials.FIELDS[i][0] for i in (1, 0, 2))
OTHER = (
    ("warm/interactive.py", "wait_read", "timeout", "90", "57", "wait"),
    ("warm/run.py", "repeated", "n", "12", "43", "run"),
)


def change(code, function, arg, old, new):
    (node,) = [
        f
        for f in ast.parse(code).body
        if isinstance(f, ast.FunctionDef) and f.name == function
    ]
    pos = [*node.args.posonlyargs, *node.args.args]
    values = dict(
        zip(
            (a.arg for a in pos[len(pos) - len(node.args.defaults) :]),
            node.args.defaults,
            strict=True,
        )
    )
    values.update(
        (a.arg, v)
        for a, v in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
    )
    val = values[arg]
    if (
        not isinstance(val, ast.Constant)
        or str(val.value) != old
        or ast.get_source_segment(code, val) != old
    ):
        raise ValueError(f"Unexpected default for {function}.{arg}")
    line = sum(len(s) for s in code.splitlines(keepends=True)[: val.lineno - 1])
    offset = line + len(code[line:].encode()[: val.col_offset].decode())
    if code[offset : offset + len(old)] != old or len(old) != len(new):
        raise ValueError("Expected a same-length replacement")
    return code[:offset] + new + code[offset + len(old) :]


def plan(files, *, joined=False):
    for band, n in enumerate(mixed.SIZES):
        header = f"Python source snapshot {n}. Each file begins with its path.\n"
        paths = source_trials.FILES[str(n)]
        arms = ("indexed", "active") if joined else ("original", "active")
        for mode in arms[::-1] if band % 2 else arms:
            tail = ACTIVE if mode != "original" else ()
            index = "end" if mode == "indexed" else "none"

            def build(values, paths=paths, tail=tail, header=header, index=index):
                return pack_context.render(
                    paths, tail, values.__getitem__, header=header, index=index
                )

            original = build(files)
            for slot, (name, func, arg, old, new, task) in enumerate(
                (*source_trials.FIELDS, *OTHER)
            ):
                path = ROOT + name
                updated = change(files[path], func, arg, old, new)
                edited = build({**files, path: updated})
                start = next(
                    i
                    for i, (a, b) in enumerate(zip(original, edited, strict=True))
                    if a != b
                )
                prompt = (
                    f"In {path}, what is the default value of the {arg} argument "
                    f"to the {func} function? Return only the integer."
                )
                for index, (phase, text, want) in enumerate(
                    (
                        ("before", original, old),
                        ("edit", edited, new),
                        ("restore", original, old),
                    )
                ):
                    experiment = "joined" if joined else "arrange"
                    group = f"{experiment}-{n}-{mode}"
                    yield (
                        {
                            "case": f"{group}-{task}-{phase}",
                            "group": group,
                            "mode": mode,
                            "phase": phase,
                            "size": n,
                            "path": path,
                            "subject": func,
                            "active": int(path in ACTIVE),
                            "slot": slot,
                            "turn": 3 * slot + index,
                            "task": task,
                            "role": "query",
                            "preload": False,
                            "raw": False,
                            "first_change": start,
                            "characters": len(text),
                        },
                        text,
                        prompt,
                        want,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--joined",
        action="store_true",
        help="Compare two moved layouts with and without the end index",
    )
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid server name")
    os.umask(0o077)
    source = Path(__file__).with_name("source.json")
    files = (
        json.loads(source.read_bytes()) if source.exists() else source_trials.collect()
    )
    with tempfile.TemporaryDirectory(dir=".") as d, args.out.open("x") as f:
        path = Path(d) / "snapshot.txt"
        for row, archive, prompt, expected in plan(files, joined=args.joined):
            start = time.perf_counter()
            path.write_bytes(archive.encode())
            result = repeat_query.measure(args.name, row, path, archive, prompt, None)
            result["file_written_from"] = start
            print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
            answer = repeat_query.score(row, result, expected)
            print(
                row["case"],
                answer["input"],
                answer["reused"],
                answer["first_text_ms"],
                answer["exact"],
                flush=True,
            )


if __name__ == "__main__":
    main()
