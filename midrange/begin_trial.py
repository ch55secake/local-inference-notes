"""Does supplying the input function's name help the model return an edit?"""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

SEED = 191428
MODES = ("free", "begun")
SIZES = (32768, 49152, 65536)
OPEN = {
    "id": "load",
    "instruction": "Use 30 as the default period.",
    "source": "def cooldown(period=10):\n    return period",
    "expected": "def cooldown(period=30):\n    return period",
}


def schedule(cases, size):
    """Assign a cache namespace and order independently, with equal cell sizes."""
    if len(cases) not in (12, 24) or size not in SIZES:
        raise ValueError("Unexpected prompt panel")
    for i in range(2):
        yield OPEN, i, i, MODES[i]
    rng = random.Random(SEED + size + len(cases))
    cells = list(itertools.product((0, 1), repeat=2)) * (len(cases) // 4)
    rng.shuffle(cells)
    for task, (slot, method) in zip(cases, cells, strict=True):
        for turn in (0, 1):
            yield task, turn, slot ^ turn, MODES[method ^ turn]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("panel", choices=("pilot", "fresh"))
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    if not all(
        os.environ.get(x) == "1" for x in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("Enable the host checks for this trial")
    root = Path.cwd()
    sys.path.insert(0, str(root))
    import quiet
    import try_edit

    samples = root / "samples"
    cases = json.loads(
        (
            samples / ("changes.json" if args.panel == "pilot" else "fresh.json")
        ).read_text()
    )
    if (
        args.panel == "fresh"
        and hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
        != "be7bf0972e5888ee1809a5ffc9eb551d649a9d2713eff93a90605df126af0d77"
    ):
        raise ValueError("Unexpected fresh function set")
    epoch, start = time.time(), time.perf_counter()
    for n in SIZES:
        path = samples / f"project-{n}.txt"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for case, turn, slot, mode in schedule(cases, n):
            group = f"opening-{args.panel}-{n}-{slot}"
            cmd = [
                sys.executable,
                "-SB",
                "ask_begin.py",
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
            ]
            if mode == "begun":
                cmd.append("--begin-function")
            before = time.perf_counter()
            quiet.before(f"{group}-{case['id']}-{mode}", root / "holds.log")
            sent = time.perf_counter()
            response = subprocess.run(
                cmd,
                input=case["source"] + "\n",
                text=True,
                capture_output=True,
                check=False,
                timeout=950,
            )
            end = time.perf_counter()
            if response.returncode:
                raise RuntimeError(response.stderr.strip() or "Command failed")
            if ("The client supplied" in response.stderr) != (mode == "begun"):
                raise RuntimeError("Unexpected assistant continuation mode")
            row = {
                "size": n,
                "case": case["id"],
                "turn": turn,
                "slot": slot,
                "mode": mode,
                "group": group,
                "project_sha256": digest,
                "source_sha256": hashlib.sha256(case["source"].encode()).hexdigest(),
                "instruction": case["instruction"],
                "checks_s": round(sent - before, 6),
                "command_s": round(end - sent, 6),
                "elapsed_s": round(end - start, 6),
                "epoch": round(epoch, 6),
                **try_edit.result(response.stderr, response.stdout),
            }
            print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
