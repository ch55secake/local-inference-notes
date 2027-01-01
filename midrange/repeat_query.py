"""Repeat two parameter questions after selected cold commands on the 32K archive."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import mixed_commands as mixed
import quiet

STARTS = ("book", "edit", "preload", "suffix")


def design():
    """Repeat in reverse order. Give every opening an independent namespace."""
    for rep in (0, 1):
        for first in STARTS[::-1] if rep else STARTS:
            tail = [(task, raw) for raw in (False, True) for task in (0, 1)]
            phases = [(int(first == "suffix"), False), *(tail[::-1] if rep else tail)]
            for turn, (task, raw) in enumerate(phases):
                yield {
                    "case": f"repeat-{rep}-{first}-{turn}",
                    "rep": rep,
                    "opener": first,
                    "size": 32768,
                    "slot": rep,
                    "turn": turn,
                    "task": task,
                    "raw": raw,
                    "role": "edit" if not turn and first == "edit" else "query",
                    "preload": first == "preload" and not turn,
                    "group": f"repeat-{rep}-{first}",
                }


def issue(name, row, path, edit, payload):
    args = mixed.flags(row, name, path, edit)
    if row.get("replay"):
        args.append("--replay-tail")
    if row["raw"]:
        args.append("--no-text-cache")
    if row["preload"]:
        args.extend(["--chat", "--preload"])
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            if row["preload"]:
                time.sleep(1.0)
            reply, report = proc.communicate(payload + "\n", timeout=125)
            if proc.returncode:
                raise RuntimeError(report[-360:])
            return {"stdout": reply, "stderr": report}
        finally:
            if proc.poll() is None:
                proc.terminate()


def score(row, result, expected):
    log = result["stderr"].splitlines()
    cleaned = "\n".join(s for s in log if not s.startswith("File preload took"))
    return mixed.score(row, {**result, "stderr": cleaned}, expected)


def measure(name, r, path, archive, payload, edit):
    checked = time.perf_counter()
    quiet.before(r["case"], Path("holds.log"))
    begin = time.perf_counter()
    fields = issue(name, r, path, edit, payload)
    end = time.perf_counter()
    return {
        **r,
        **fields,
        "checked": checked,
        "begin": begin,
        "end": end,
        "file_sha256": mixed.digest(archive),
        "prompt_sha256": mixed.digest(payload),
        "instruction": edit,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid run name")
    os.umask(0o077)
    path = Path("samples/project-32768.txt")
    archive = path.read_text()
    changes = json.loads(Path("samples/changes.json").read_text())
    with args.out.open("x") as fh:
        for r in design():
            payload, edit, expected = mixed.inputs(r, archive, changes)
            out = measure(args.name, r, path, archive, payload, edit)
            print(json.dumps(out, separators=(",", ":")), file=fh, flush=True)
            answer = score(r, out, expected)
            print(
                r["case"],
                answer["input"],
                answer["reused"],
                answer["first_text_ms"],
                answer["reply"][:22] if r["role"] == "query" else "edit",
                answer["exact"],
                flush=True,
            )


if __name__ == "__main__":
    main()
