"""Switch between one-shot file questions and edits, preserving only the prefix."""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import quiet
import try_edit
from target import unfence

SIZES = (32768, 49152, 65536)
QUERIES = (
    ("context/bench.py", "book"),
    ("context/holdout.py", "suffix"),
    ("context/junction.py", "choose"),
    ("rtx3060/qwen35/stride/analyse.py", "group_pairs"),
    ("rtx3060/qwen35/stride/audit.py", "planned"),
    ("rtx3060/qwen35/stride/bench.py", "parse_widths"),
    ("rtx3060/qwen35/stride/position_report.py", "comparison"),
    ("rtx3060/qwen35/warm/cold.py", "snapshot"),
    ("rtx3060/qwen35/warm/interactive.py", "wait_read"),
    ("rtx3060/qwen35/warm/messages.py", "request"),
    ("rtx3060/qwen35/warm/run.py", "repeated"),
    ("rtx3060/qwen35/warm/track.py", "take"),
)


def schedule():
    """Two independent histories per size. Only the first two requests see a cold file."""
    for band, n in enumerate(SIZES):
        for j in range(4):
            for phase in (0, 1):
                order = (0, 1) if (j + phase) % 2 == 0 else (1, 0)
                for slot in order:
                    role = ("query", "edit")[(slot + band + phase) % 2]
                    turn = j * 2 + phase
                    yield {
                        "case": f"mix-{n}-{turn}-{slot}-{role}",
                        "size": n,
                        "turn": turn,
                        "slot": slot,
                        "role": role,
                        "task": j + 4 * band,
                        "group": f"mix-{n}-{slot}",
                    }


def question(archive, index):
    return ask_parameter(archive, *QUERIES[index])


def ask_parameter(archive, path, name):
    file = archive.split(f"\n=== {path} ===\n")[1].split("\n=== ", 1)[0]
    (function,) = [
        f
        for f in ast.parse(file).body
        if isinstance(f, ast.FunctionDef) and f.name == name
    ]
    want = function.args.args[-1].arg
    prompt = (
        f"In {path}, what is the name of the last positional parameter of the "
        f"top-level Python function {name}? Return only its name without quotes."
    )
    return prompt, want


def inputs(r, archive, changes):
    index = r["task"]
    if r["role"] == "query":
        prompt, want = question(archive, index)
        return prompt, None, want
    task = changes[index]
    return task["source"], task["instruction"], task["expected"]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def score(r, response, expected):
    parsed = try_edit.result(response["stderr"], response["stdout"])
    submitted = parsed["reply"]
    cleaned = unfence(submitted) if r["role"] == "edit" else submitted
    return {**parsed, "exact": int(cleaned == expected and parsed["finish"] == "stop")}


def flags(r, name, path, edit):
    command = [
        sys.executable,
        "-SB",
        "ask9.py",
        name,
        "--context",
        str(path),
        "--keep-file",
        "--cache-group",
        r["group"],
        "--gaps",
        "--seed",
        "731",
        "--temperature",
        "0",
    ]
    if edit is None:
        command += ["--max-tokens", "24"]
    else:
        command += ["--edit", edit, "--source-drafts", "--drafts", "13"]
    return command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid server name")
    os.umask(0o077)
    samples = Path("samples")
    changes = json.loads((samples / "changes.json").read_bytes())
    with args.out.open("x") as sink:
        for row in schedule():
            path = samples / f"project-{row['size']}.txt"
            archive = path.read_text(encoding="utf-8")
            payload, edit, expected = inputs(row, archive, changes)
            cmd = flags(row, args.name, path, edit)
            check = time.perf_counter()
            quiet.before(row["case"], Path("holds.log"))
            begin = time.perf_counter()
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                input=payload + "\n",
                timeout=180,
                check=False,
            )
            stop = time.perf_counter()
            if result.returncode:
                raise RuntimeError(result.stderr[-400:])
            record = {
                **row,
                "file_sha256": digest(archive),
                "prompt_sha256": digest(payload),
                "instruction": edit,
                "checked": check,
                "begin": begin,
                "end": stop,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
            print(json.dumps(record, separators=(",", ":")), file=sink, flush=True)
            parsed = score(row, record, expected)
            print(
                row["case"],
                parsed["input"],
                parsed["reused"],
                parsed["first_text_ms"],
                round(stop - begin, 3),
                parsed["exact"],
                flush=True,
            )


if __name__ == "__main__":
    main()
