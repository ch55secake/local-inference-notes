"""Run the installed client on the user's requests, including timing and gap text."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from trial import CASES

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tag")
parser.add_argument("--home", type=Path, default=Path.home() / "qwen35")
args = parser.parse_args()
tag = args.tag
assert re.fullmatch(r"[a-z0-9]+", tag)
home = args.home.resolve()
with Path(tag + ".cli").open("x") as out:
    for quick in (False, True):
        for case in "ch":
            cmd = ["python3", "-SB", "ask9.py", tag, "--gaps"]
            if quick:
                cmd.append("--quick")
            proc = subprocess.run(
                cmd,
                input=CASES[case] + "\n",
                cwd=home,
                text=True,
                capture_output=True,
                timeout=100,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr)
            match = re.search(
                r"(\d+) ms to first text, ([0-9.]+) tokens/s while streaming, (\d+) tokens in ([0-9.]+) s .* finish stop\nText gaps in ms, median ([0-9.]+), p95 ([0-9.]+), longest ([0-9.]+), (\d+) over 100 ms",
                proc.stderr,
            )
            if not match or (("Quick mode uses" in proc.stderr) != quick):
                raise RuntimeError(proc.stderr)
            info = dict(
                zip(
                    (
                        "first_ms",
                        "decode_tps",
                        "generated",
                        "seconds",
                        "gap50",
                        "gap95",
                        "gapmax",
                        "gapcount",
                    ),
                    map(float, match.groups()),
                    strict=True,
                )
            )
            info.update(
                quick=quick,
                case=case,
                reply=proc.stdout.removesuffix("\n"),
                stderr=proc.stderr,
            )
            print(json.dumps(info), file=out, flush=True)
            print(case, quick, proc.stderr.strip(), flush=True)
