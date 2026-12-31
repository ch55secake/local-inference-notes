"""Run one mode from a new Focus Edit server, including every load and pause."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

MODES = ("neural", "source")
BLOCKS = (0, 1)


def schedule(sizes, opening, cases, block):
    if block not in BLOCKS or len(sizes) != 3 or len(cases) != 12:
        raise ValueError("Expected three archives and twelve functions")
    step = 1 if block == 0 else -1
    for n in sizes[::step]:
        yield n, opening
        for case in cases[::step]:
            yield n, case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--block", required=True, type=int, choices=BLOCKS)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    if any(
        os.getenv(flag) != "1" for flag in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("The timed protocol includes both host checks")
    # Use the client and samples from the unmodified archive under test.
    root = Path.cwd()
    sys.path.insert(0, str(root))
    import try_edit

    if try_edit.HERE != root:
        raise RuntimeError("Run from the extracted Focus Edit client")
    cases = json.loads((root / "samples/changes.json").read_text())
    epoch = time.time()
    start = time.perf_counter()
    for n, task in schedule(try_edit.SIZES, try_edit.PRIME, cases, args.block):
        row = try_edit.run(args.name, n, task, 0, 0, args.mode)
        row["elapsed_s"] = round(time.perf_counter() - start, 6)
        row["epoch"] = round(epoch, 6)
        print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
