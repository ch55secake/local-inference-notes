"""Time the local process through its first visible stdout byte on Linux."""

import argparse
import json
import os
import re
import select
import subprocess
import time
from pathlib import Path

from run import FIVE


def measure(name, flags):
    home = Path(name + ".local").resolve(strict=True).parent
    cmd = ["python3", "-SB", "ask9.py", name, "--no-wait", "--gaps", *flags]
    prompt = FIVE[0] + "\n"
    clock = time.perf_counter
    started = clock()
    with subprocess.Popen(
        cmd,
        cwd=home,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as p:
        p.stdin.write(prompt.encode())
        p.stdin.close()
        p.stdin = None
        data = b""
        while not data.strip():
            if not select.select([p.stdout], [], [], 90)[0]:
                p.kill()
                raise TimeoutError("No output")
            bit = os.read(p.stdout.fileno(), 4096)
            if not bit:
                raise RuntimeError(p.stderr.read(500))
            data += bit
        first = (clock() - started) * 1e3
        try:
            rest, stderr = p.communicate(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
            raise
        elapsed = clock() - started
        assert p.returncode == 0
    reply = (data + rest).decode().removesuffix("\n")
    msg = stderr.decode()
    m = re.search(
        r"(\d+) ms to first text, [0-9.]+ tokens/s while streaming, (\d+) tokens in ([0-9.]+) s",
        msg,
    )
    assert m, msg
    assert "finish stop" in msg
    return {
        "flags": flags,
        "first_wall_ms": first,
        "first_request_ms": int(m[1]),
        "tokens": int(m[2]),
        "seconds": float(m[3]),
        "wall_s": elapsed,
        "reply": reply,
        "stderr": msg,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    assert re.fullmatch("[A-Za-z0-9_-]+", args.name)
    answers = {}
    with Path(args.name + "wall.report").open("x") as f:
        for flags in [["--quick"], [], ["--quick", "--raw"], [], ["--quick"]]:
            x = measure(args.name, flags)
            assert answers.setdefault(tuple(flags), x["reply"]) == x["reply"]
            print(json.dumps(x), file=f, flush=True)
            print(
                flags,
                round(x["first_wall_ms"], 1),
                x["first_request_ms"],
                round(x["wall_s"], 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
