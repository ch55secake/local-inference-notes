"""Randomize CPU text reuse while keeping both prompts at the function name."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import begin_trial

SAMPLE_HASH = "be7bf0972e5888ee1809a5ffc9eb551d649a9d2713eff93a90605df126af0d77"
PROGRAM_HASH = "476d94a57146e4ddf1c01cfa3581f296f9de4043d481b370fe7639159c5d937b"


def schedule(cases, size):
    for case, order, slot, variant in begin_trial.schedule(cases, size):
        yield case, order, slot, "blocks" if variant == "begun" else "whole"


def command(endpoint, path, group, instruction, mode):
    if mode not in ("whole", "blocks"):
        raise ValueError(mode)
    return [
        sys.executable,
        "-SB",
        "ask_name.py",
        endpoint,
        "--context",
        str(path),
        "--edit",
        instruction,
        "--cache-group",
        group,
        "--gaps",
        "--seed",
        "731",
        "--source-drafts",
        "--begin-function",
        *(["--no-text-cache"] if mode == "whole" else []),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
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
    cases = json.loads((samples / "fresh.json").read_text())
    digest = hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
    if (
        digest != SAMPLE_HASH
        or hashlib.sha256((root / "ask_name.py").read_bytes()).hexdigest()
        != PROGRAM_HASH
    ):
        raise ValueError("Use the recorded client and 24 additional functions")
    epoch, start = time.time(), time.perf_counter()
    for n in begin_trial.SIZES:
        path = samples / f"project-{n}.txt"
        project = hashlib.sha256(path.read_bytes()).hexdigest()
        for case, turn, slot, mode in schedule(cases, n):
            group = f"opening-cache-{n}-{slot}"
            cmd = command(args.name, path, group, case["instruction"], mode)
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
            if response.returncode or "The client supplied" not in response.stderr:
                raise RuntimeError(response.stderr.strip() or "Unexpected reply")
            row = {
                "size": n,
                "case": case["id"],
                "turn": turn,
                "slot": slot,
                "mode": mode,
                "group": group,
                "project_sha256": project,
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
