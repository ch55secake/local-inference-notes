"""Run the actual client, recording timings including any wait at startup."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from run import FIVE, repeated


def cases(suite):
    if suite == "start":
        yield "first", FIVE[0], ["--quick"]
        yield "normal", FIVE[0], []
        yield "raw", FIVE[0], ["--quick", "--raw"]
        yield "write", FIVE[0], ["--write"]
        yield "both", FIVE[0], ["--write", "--quick"]
        yield "greedy", FIVE[0], ["--temperature", "0", "--max-tokens", "120"]
        yield "unit", FIVE[0], ["--temperature", "1", "--max-tokens", "120"]
        yield (
            "unit-quick",
            FIVE[0],
            ["--temperature", "1", "--quick", "--max-tokens", "120"],
        )
    if suite == "long":
        yield "capped", FIVE[-1], ["--quick"]
        yield "extended", FIVE[1], ["--write", "--long"]
        yield "repeat", FIVE[0], ["--quick"]
    if suite == "idle":
        yield "return", FIVE[0], ["--quick"]
        yield "repeat", FIVE[0], ["--quick"]


def run(suite, tag, home):
    with Path(tag + suite + ".cli").open("x") as out:
        for name, text, flags in cases(suite):
            cmd = ["python3", "-SB", "ask9.py", tag, "--gaps", *flags]
            before = time.perf_counter()
            proc = subprocess.run(
                cmd,
                input=text + "\n",
                cwd=home,
                text=True,
                capture_output=True,
                timeout=1020,
                check=False,
            )
            wall = time.perf_counter() - before
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            match = re.search(
                r"(\d+) ms to first reported token.\n(\d+) ms to first text, ([0-9.]+) tokens/s while streaming, (\d+) tokens in ([0-9.]+) s .* finish (stop|length)\nText gaps in ms, median ([0-9.]+), p95 ([0-9.]+), longest ([0-9.]+), (\d+) over 100 ms",
                proc.stderr,
            )
            if not match or (
                ("Quick mode uses" in proc.stderr) != ("--quick" in flags)
            ):
                raise RuntimeError(proc.stderr)
            fields = list(match.groups())
            reason = fields.pop(5)
            info = dict(
                zip(
                    (
                        "first_token_ms",
                        "visible_ms",
                        "decode_tps",
                        "generated",
                        "seconds",
                        "gap50",
                        "gap95",
                        "gapmax",
                        "gapcount",
                    ),
                    map(float, fields),
                    strict=True,
                )
            )
            reply = proc.stdout.removesuffix("\n")
            dup, high = repeated(reply)
            info.update(
                case=name,
                prompt=text,
                finish=reason,
                flags=flags,
                wall_s=wall,
                reply=reply,
                dup12=dup,
                repeats=high,
                stderr=proc.stderr,
            )
            assert ("token limit" in proc.stderr) == (reason == "length")
            print(json.dumps(info), file=out, flush=True)
            print(name, proc.stderr.strip(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("suite", choices=["start", "long", "idle"])
    args = p.parse_args()
    assert re.fullmatch("[a-zA-Z0-9_-]+", args.tag)
    run(args.suite, args.tag, Path(args.tag + ".local").resolve().parent)
