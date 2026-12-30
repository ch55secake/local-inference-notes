"""Measure enter-to-text latency in a persistent, stateless terminal client."""

import argparse
import json
import os
import re
import select
import subprocess
import time
from pathlib import Path

from run import FIVE


def wait_read(stream, timeout=90):
    if not select.select([stream], [], [], timeout)[0]:
        raise TimeoutError("Timed out waiting for the local test client")
    data = os.read(stream.fileno(), 4096)
    if not data:
        raise EOFError("Client exited early")
    return data


def run(tag):
    path = Path(tag + ".local").resolve(strict=True)
    ref = [json.loads(x) for x in Path(tag + "wall.report").read_text().splitlines()]
    expected = {tuple(r["flags"]): r["reply"] for r in ref}
    with Path(tag + "interactive.report").open("x") as target:
        for flags in [("--quick",), (), ("--quick", "--raw")]:
            want = (expected[flags] + "\n").encode()
            cmd = [
                "python3",
                "-SB",
                "ask9.py",
                tag,
                "--interactive",
                "--no-wait",
                "--gaps",
                *flags,
            ]
            start = time.perf_counter()
            with subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                cwd=path.parent,
            ) as p:
                try:
                    messages = b""
                    while b"Ready for prompts." not in messages:
                        messages += wait_read(p.stderr)
                    init_ms = (time.perf_counter() - start) * 1000
                    for rep in range(3):
                        # No prefix reuse, no chat history, and an ignored blank line.
                        prompt = ("\n" + FIVE[0] + "\n").encode()
                        t = time.perf_counter()
                        assert p.stdin.write(prompt) == len(prompt)
                        out = b""
                        while not out.strip():
                            out += wait_read(p.stdout)
                        first = 1000 * (time.perf_counter() - t)
                        while len(out) < len(want):
                            out += wait_read(p.stdout)
                        assert out == want
                        message = b""
                        while b"over 100 ms" not in message:
                            message += wait_read(p.stderr)
                        wall = time.perf_counter() - t
                        txt = message.decode()
                        m = re.search(
                            r"(\d+) ms to first text, [0-9.]+ tokens/s while streaming, (\d+) tokens in ([0-9.]+) s",
                            txt,
                        )
                        assert m and "finish stop" in txt, txt
                        info = {
                            "flags": flags,
                            "trial": rep,
                            "init_ms": init_ms,
                            "first_wall_ms": first,
                            "first_request_ms": int(m[1]),
                            "tokens": int(m[2]),
                            "seconds": float(m[3]),
                            "wall_s": wall,
                            "reply": out.decode().removesuffix("\n"),
                            "stderr": txt,
                        }
                        print(json.dumps(info), file=target, flush=True)
                        print(
                            flags,
                            rep,
                            round(first, 1),
                            int(m[1]),
                            round(wall, 3),
                            flush=True,
                        )
                    p.stdin.close()
                    p.wait(timeout=20)
                    assert p.returncode == 0
                finally:
                    if p.poll() is None:
                        p.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    assert re.fullmatch("[a-z0-9]+", args.name)
    run(args.name)
