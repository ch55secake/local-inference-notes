"""Time an attached file, a follow-up and a late edit on the local chat server."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path


def exercise(name, doc, sample, *, demo=False):
    old, edited, question, before, after, follow, earlier = sample
    doc.write_text(old)
    cmd = [
        sys.executable,
        "-SB",
        "ask9.py",
        name,
        "--chat",
        "--context",
        str(doc),
        "--gaps",
        "--temperature",
        "0",
        "--max-tokens",
        "24",
    ]
    with subprocess.Popen(
        cmd,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as proc:

        def command(line, pattern):
            print(line, file=proc.stdin, flush=True)
            buf = []
            for result in proc.stdout:
                buf.append(result)
                if re.search(pattern, result):
                    return "".join(buf)
            raise RuntimeError(f"Expected {pattern} in client response")

        def probe(stage, expected, prompt=question):
            reply = command(prompt, r"tokens in .*finish stop")
            match = re.search(r"([\d,]+) input tokens, ([\d,]+) reused", reply)
            if not match or expected not in reply.splitlines():
                raise RuntimeError(
                    "The client did not retrieve the expected ticket or report reuse"
                )
            n, hit = (int(z.replace(",", "")) for z in match.groups())
            delay = re.search(r"(\d+) ms to first text, (?:.* )?\d+ tokens in", reply)
            reported = re.search(r"(\d+) ms to first reported token\.", reply)
            if not delay or not reported:
                raise RuntimeError("The client did not report token and text timing")
            if demo:
                print(
                    f"{stage:<14}  {expected:>8}  {n:>8,}  {hit:>8,}  {int(reported[1]):>8,}  {int(delay[1]):>7,}",
                    flush=True,
                )
                return n, hit
            print(
                json.dumps(
                    {
                        "answer": expected,
                        "input": n,
                        "reused": hit,
                        "first_text_ms": int(delay[1]),
                    }
                ),
                flush=True,
            )
            return n, hit

        try:
            n, _ = probe("First question", before)
            command(":reload", "unchanged")
            more, prior = probe("Follow-up", earlier, follow)
            if more <= n or prior < n - 1024:
                raise RuntimeError("History or prefix missing on a follow-up")
            command(":reset", "history cleared")
            same, hit = probe("Reset", before)
            if same != n or hit < n - 1024:
                raise RuntimeError("The unchanged file had too little reuse")
            doc.write_text(edited)
            command(":reload", "Earlier turns cleared")
            m, changed = probe("Late edit", after)
            if not demo and not 0 < changed < m - 512:
                raise RuntimeError("Unexpected reuse after changing the ticket")
            if demo:
                doc.write_text(old)
                command(":reload", "Earlier turns cleared")
                probe("Undo", before)
            doc.write_text("")
            command(":reload", "Kept the previous file")
            proc.stdin.close()
            if proc.wait(timeout=10) != 0:
                raise RuntimeError("The client failed at exit")
        finally:
            if proc.poll() is None:
                proc.terminate()


def unpack(items):
    old, question, before, after, follow, earlier = items
    if old.count(before) != 1 or after in old or len(after) != len(before):
        raise ValueError("Unexpected ticket fixture")
    return [old, old.replace(before, after), question, before, after, follow, earlier]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", help="Running private server in the Focus directory")
    p.add_argument("--size", type=int, choices=(32768, 49152, 65536), default=32768)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Choose the server name used at startup")
    os.umask(0o077)
    os.chdir(Path(__file__).resolve().parent)
    path = Path("samples") / f"{args.size}.json"
    if path.is_file():
        sample = unpack(json.loads(path.read_text()))
    else:
        p.error("Run from the Focus package on the GPU host")

    def expire(*_):
        raise TimeoutError("The file trial timed out")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(240)
    print(
        "Temporary log on the running server. Earlier requests may already be cached."
    )
    print(
        f"{'Step':<14}  {'Ticket':>8}  {'Input':>8}  {'Reused':>8}  {'Token ms':>8}  {'Text ms':>7}",
        flush=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        exercise(args.name, Path(tmp) / "test.txt", sample, demo=True)
    print("All five tickets matched. The temporary file was removed.")


if __name__ == "__main__":
    main()
