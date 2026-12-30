"""Recreate the 24 new function edits from the pre-study Git snapshot."""

import argparse
import ast
import hashlib
import io
import json
import subprocess
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "7c7853ea6f16fa019625e9f5c627480851b5c733"


def original(path, name):
    raw = subprocess.check_output(
        ["git", "show", SNAPSHOT + ":" + path], cwd=ROOT
    ).decode()
    (fn,) = (
        n
        for n in ast.parse(raw).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    return ast.get_source_segment(raw, fn)


def rename(text, mapping):
    tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    names = {t.string for t in tokens if t.type == tokenize.NAME}
    assert mapping.keys() <= names and names.isdisjoint(mapping.values())
    out = [
        t._replace(string=mapping[t.string])
        if t.type == tokenize.NAME and t.string in mapping
        else t
        for t in tokens
    ]
    return tokenize.untokenize(out)


def examples():
    # Every block of four contains all four edit types. The expected string
    # is fixed before running the model and is never sent to the engine.
    literal = [
        (
            "explorer/build",
            "item_name",
            "Shorten the fallback preview limit from 72 to 54 characters in both places.",
            [("[:72]", "[:54]"), ("> 72", "> 54")],
        ),
        (
            "residency/analyse",
            "generate",
            "Round floating point values to six decimal places instead of four.",
            [("round(v, 4)", "round(v, 6)")],
        ),
        (
            "residency/experiment",
            "only_engine",
            "Change the GPU query timeout from 30 seconds to 60 seconds.",
            [("timeout=30", "timeout=60")],
        ),
        (
            "scripts/export_terminal",
            "export",
            "Use ZIP compression level 6 instead of 9.",
            [("compresslevel=9", "compresslevel=6")],
        ),
        (
            "vocabulary/engine",
            "settings",
            "Accept at most three settings and update the error message to say one to three.",
            [("<= 4", "<= 3"), ("one to four", "one to three")],
        ),
        (
            "vocabulary/analyse",
            "ci",
            "Set the default to 5000 rounds. Use the 0.05 and 0.95 quantiles for a 90% interval.",
            [("rounds=10000", "rounds=5000"), ("0.025", "0.05"), ("0.975", "0.95")],
        ),
    ]
    names = [
        ("vocabulary/stage", "plugin", {"package": "target_pkg", "init": "init_file"}),
        ("vocabulary/proof", "audit", {"endpoints": "stops", "missing": "unavailable"}),
        (
            "residency/pages",
            "mapped",
            {"signature": "before_id", "cursor": "file_start"},
        ),
        ("explorer/build", "pack", {"cases": "examples", "paired": "trials"}),
        ("scripts/replay", "main", {"source": "archive", "root": "scratch"}),
        (
            "vocabulary/terminal",
            "request",
            {"proposal": "list_name", "start": "entered"},
        ),
    ]
    renames = [
        (
            p,
            fn,
            "Rename the identifiers "
            + " and ".join(f"{a} to {b}" for a, b in mapping.items())
            + ". Update every use including any parameter. Keep strings, keys and comments unchanged.",
            mapping,
        )
        for p, fn, mapping in names
    ]
    insert = [
        (
            "scripts/verify",
            "tree",
            'Skip Thumbs.db files too. Add a separate if f == "Thumbs.db": check and an indented continue immediately before the .DS_Store check.',
            [
                (
                    '            if f == ".DS_Store":',
                    '            if f == "Thumbs.db":\n                continue\n            if f == ".DS_Store":',
                )
            ],
        ),
        (
            "explorer/labels",
            "encode",
            "Add a single line assert pieces right before writing the file.",
            [("    FILE.write_text", "    assert pieces\n    FILE.write_text")],
        ),
        (
            "vocabulary/engine",
            "plan",
            'At the start of the function, insert an if repeats < 1: guard with raise ValueError("Expected positive repeats") on the next indented line.',
            [
                (
                    "    orders = ordering",
                    '    if repeats < 1:\n        raise ValueError("Expected positive repeats")\n    orders = ordering',
                )
            ],
        ),
        (
            "vocabulary/analyse",
            "summary",
            'After the stopped field, insert a single line with "stopped_pct": 100 * sum(r["finish"] == "stop" for r in rows) / len(rows),',
            [
                (
                    '        "exact": passed,',
                    '        "stopped_pct": 100 * sum(r["finish"] == "stop" for r in rows) / len(rows),\n        "exact": passed,',
                )
            ],
        ),
        (
            "hardware/catalogue",
            "inventory",
            'Insert the entry "shards": len(files), on its own line immediately before the files entry in the return value.',
            [
                (
                    '        "files": {',
                    '        "shards": len(files),\n        "files": {',
                )
            ],
        ),
        (
            "vocabulary/screen",
            "records",
            'Add assert row["prompt"] on a new line directly before the call to seen.add.',
            [("        seen.add(", '        assert row["prompt"]\n        seen.add(')],
        ),
    ]
    delete = [
        (
            "residency/analyse",
            "metrics",
            "Remove the memory_stall_ms and swap_delta_mib fields from the returned dictionary.",
            [
                (
                    '        "memory_stall_ms": p["memory_stall_us"] / 1000,\n        "swap_delta_mib": p["swap_bytes"] / MIB,\n',
                    "",
                )
            ],
        ),
        (
            "vocabulary/cohorts",
            "slices",
            "Drop the no-major and both-exact filters from the list. Keep the repetition logic.",
            [
                (
                    '        ("no-major", lambda a, b: faults(a) + faults(b) == 0),\n        ("both-exact", lambda a, b: passed(a) and passed(b)),\n',
                    "",
                )
            ],
        ),
        (
            "vocabulary/proof",
            "inputs",
            "Remove the optional prompt_tokens check, including its if statement and the nested assertion.",
            [
                (
                    '        if "prompt_tokens" in row:\n            assert row["prompt_tokens"] == len(item["ids"]), item["case"]\n',
                    "",
                )
            ],
        ),
        (
            "vocabulary/generalize",
            "encode",
            "Remove the optional compile branch so the tokenizer is used immediately after loading.",
            [('    if hasattr(tok, "compile"):\n        tok = tok.compile()\n', "")],
        ),
        (
            "explorer/build",
            "paired_engine",
            "Delete only the call to proof.audit. Keep the support lookup and absent list.",
            [("            proof.audit(r, support)\n", "")],
        ),
        (
            "residency/experiment",
            "calibration",
            "Remove per-prompt process tracking. Keep only result = [] at initialization, remove the start snapshot and proc.append, and omit proc from the return tuple. Keep the entered and ready snapshots.",
            [
                ("result, proc = [], []", "result = []"),
                ("        start = snapshot(api, engine, group)\n", ""),
                (
                    "        proc.append(delta(snapshot(api, engine, group), start))\n",
                    "",
                ),
                ("result, proc, delta(", "result, delta("),
            ],
        ),
    ]
    columns = {
        "literal": literal,
        "rename": renames,
        "insert": insert,
        "delete": delete,
    }
    for j in range(6):
        for i in range(4):
            kind = list(columns)[(i + j) % 4]
            file, name, task, changes = columns[kind][j]
            file += ".py"
            source = original(file, name)
            if kind == "rename":
                expected = rename(source, changes)
            else:
                expected = source
                for a, b in changes:
                    assert expected.count(a) == 1, (file, name, a)
                    expected = expected.replace(a, b)
            ast.parse(expected)
            yield {
                "file": file,
                "name": name,
                "kind": kind,
                "source": source,
                "expected": expected,
                "instruction": task,
                "sha256": hashlib.sha256(source.encode()).hexdigest(),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Create tasks.json in a fresh directory"
    )
    args = parser.parse_args()
    path = Path(__file__).with_name("tasks.json")
    payload = json.dumps(list(examples()), indent=2) + "\n"
    if args.write:
        with path.open("x") as f:
            f.write(payload)
    else:
        assert path.read_text() == payload
    print("Reconstructed 24 reference edits from", SNAPSHOT)
