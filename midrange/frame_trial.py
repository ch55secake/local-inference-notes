"""Compare alternative reply openings after a 65K pilot. Never run an edit."""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

SEED = 618134
MODES = ("free", "begun", "plain", "marked", "marked-name", "language")
ORIGINAL = "628139e3503c587dab0817f832360b69fdf1a911f2ae145b2e0ccb0d8184528f"


def script(text):
    """Reuse the same continuation and scoring path except for the literal opening."""

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Mismatched opening client")
        text = text.replace(old, new)

    if hashlib.sha256(text.encode()).hexdigest() != ORIGINAL:
        raise ValueError("Start from the measured pilot command")
    change(
        "args = ap.parse_args()",
        f'ap.add_argument("--frame",choices={MODES!r},default="free")\nargs = ap.parse_args()\nargs.begin_function = args.frame!="free"',
    )
    change(
        "        opening = prefix[0]",
        r"""        opening = prefix[0]
        if args.frame in ("plain","marked-name"):
            opening=opening[:-1].rstrip()
        mark=chr(96)*3+"python"
        if args.frame in ("marked","marked-name"):
            opening=mark+"\n"+opening
        elif args.frame=="language":
            opening=mark""",
    )
    change(
        "The client supplied the original function name and opening parenthesis.",
        "The client supplied a reply opening.",
    )
    compile(text, "ask_frame.py", "exec")
    return text


def plan(cases):
    if len(cases) != 12:
        raise ValueError("Use the twelve pilot tasks")
    rng = random.Random(SEED)
    for block in range(2):
        order = list(MODES)
        rng.shuffle(order)
        for i, case in enumerate(cases[block * 6 : block * 6 + 6]):
            for j in range(6):
                yield case, order[(i + j) % 6], j, (j + block) % 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Use a local name")
    if not all(
        os.environ.get(x) == "1" for x in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("Enable the host checks.")
    root = Path.cwd()
    sys.path.insert(0, str(root))
    import quiet
    import try_edit

    with (root / "ask_frame.py").open("x") as stream:
        stream.write(script((root / "ask_begin.py").read_text()))
    tasks = json.loads((root / "samples/changes.json").read_text())
    path = root / "samples/project-65536.txt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for case, mode, turn, slot in plan(tasks):
        group = f"opening-pilot-65536-{slot}"
        command = [
            sys.executable,
            "-SB",
            "ask_frame.py",
            args.name,
            "--context",
            str(path),
            "--edit",
            case["instruction"],
            "--cache-group",
            group,
            "--gaps",
            "--seed",
            "731",
            "--source-drafts",
            "--frame",
            mode,
        ]
        quiet.before("frame-" + case["id"] + "-" + mode, root / "holds.log")
        start = time.perf_counter()
        response = subprocess.run(
            command,
            input=case["source"] + "\n",
            capture_output=True,
            text=True,
            timeout=360,
            check=False,
        )
        elapsed = time.perf_counter() - start
        if response.returncode:
            raise RuntimeError(response.stderr[-450:])
        if ("supplied a reply opening" in response.stderr) != (mode != "free"):
            raise ValueError(mode)
        row = {
            "case": case["id"],
            "mode": mode,
            "slot": slot,
            "turn": turn,
            "project_sha256": digest,
            "source_sha256": hashlib.sha256(case["source"].encode()).hexdigest(),
            "instruction": case["instruction"],
            "command_s": round(elapsed, 6),
            **try_edit.result(response.stderr, response.stdout),
        }
        print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
