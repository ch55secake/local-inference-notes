"""Ask three related questions about each function while switching between two sessions."""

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

SIZES = begin_trial.SIZES
TRIAL = 711205
SAMPLES = "be7bf0972e5888ee1809a5ffc9eb551d649a9d2713eff93a90605df126af0d77"


def tasks(cases, repeat=False):
    """Same prompts per arm. Reverse policy order on the repeat."""
    if (
        hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
        != SAMPLES
    ):
        raise ValueError("Unexpected set of functions")
    for band, n in enumerate(SIZES):
        if repeat and n != 65536:
            continue
        for order in (0, 1):
            enabled = order ^ (band % 2) ^ int(repeat)
            for slot in (0, 1):
                yield n, order, enabled, slot, "open", begin_trial.OPEN
            for j in range(4):
                for phase in ("copy", "edit", "check"):
                    for slot in (0, 1):
                        i = band * 8 + j * 2 + slot
                        case = cases[23 - (i - band * 8) if repeat else i].copy()
                        if phase == "copy":
                            case.update(
                                instruction="Return the function exactly as written without any change.",
                                expected=case["source"],
                            )
                        elif phase == "check":
                            case["instruction"] = (
                                "Preserve comments and layout. " + case["instruction"]
                            )
                        yield n, order, enabled, slot, phase, case


def tag(n, enabled, slot, repeat):
    return f"project-{TRIAL}-{int(repeat)}-{n}-{enabled}-{slot}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Use a local name")
    if not all(
        os.environ.get(var) == "1" for var in ("RAKE_COOL_GAPS", "RAKE_WAIT_FOR_BUILD")
    ):
        parser.error("Enable the host checks.")
    root = Path.cwd()
    sys.path.insert(0, str(root))
    import quiet
    import try_edit

    samples = root / "samples"
    cases = json.loads((samples / "fresh.json").read_text())
    start = time.perf_counter()
    stamp = time.time()
    for n, order, enabled, slot, phase, case in tasks(cases, args.repeat):
        group = tag(n, enabled, slot, args.repeat)
        path = samples / f"project-{n}.txt"
        cmd = [
            sys.executable,
            "-SB",
            "ask9.py",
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
        if enabled:
            cmd.append("--keep-file")
        before = time.perf_counter()
        quiet.before("-".join([group, case["id"], phase]), root / "holds.log")
        sent = time.perf_counter()
        response = subprocess.run(
            cmd,
            input=case["source"] + "\n",
            text=True,
            capture_output=True,
            timeout=450,
            check=False,
        )
        end = time.perf_counter()
        if response.returncode:
            raise RuntimeError(response.stderr[-350:])
        row = {
            "case": case["id"],
            "size": n,
            "phase": phase,
            "slot": slot,
            "group": group,
            "order": order,
            "enabled": enabled,
            "project_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(case["source"].encode()).hexdigest(),
            "instruction": case["instruction"],
            "command_s": round(end - sent, 6),
            "checks_s": round(sent - before, 6),
            "epoch": round(stamp, 6),
            "elapsed_s": round(end - start, 6),
            **try_edit.result(response.stderr, response.stdout),
        }
        print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
