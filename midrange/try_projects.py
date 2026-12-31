"""Switch between three synthetic logs, edit a ticket and restore it."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import quiet
from try_file import unpack

ROOT = Path(__file__).resolve().parent
SIZES = (32768, 49152, 65536)


def visits(samples):
    for stage, which in (("open", 0), ("edit", 1), ("undo", 0)):
        for name, size in zip("ABC", SIZES, strict=True):
            row = unpack(samples[size])
            # The three logs use the same generator. Give each a distinct
            # first page, stable across all three visits to the file.
            doc = f"Deployment records for site {name}.\n" + row[which]
            yield name, stage, doc, row[2], row[3 + which]


def result(log, answer):
    usage = re.search(r"([\d,]+) input tokens, ([\d,]+) reused", log)
    latency = re.search(
        r"(\d+) ms to first text, .*?(\d+) tokens in ([\d.]+) s .*?finish (\w+)", log
    )
    if not usage or not latency:
        raise ValueError("Missing token counts or client timing")
    return {
        "input": int(usage[1].replace(",", "")),
        "reused": int(usage[2].replace(",", "")),
        "first_text_ms": int(latency[1]),
        "output": int(latency[2]),
        "client_s": float(latency[3]),
        "finish": latency[4],
        "reply": answer.strip(),
    }


def exercise(server, policy, folder, samples):
    for name, stage, body, question, answer in visits(samples):
        doc = folder / f"{name}.txt"
        doc.write_text(body, encoding="utf-8")
        cmd = [
            sys.executable,
            "-SB",
            "ask9.py",
            server,
            "--context",
            str(doc),
            "--checkpoints",
            policy,
            "--gaps",
            "--temperature",
            "0",
            "--max-tokens",
            "24",
        ]
        start = time.perf_counter()
        if (
            os.environ.get("RAKE_WAIT_FOR_BUILD") == "1"
            or os.environ.get("RAKE_COOL_GAPS") == "1"
        ):
            quiet.before(f"{stage}-{name}", folder / "holds.log")
        sent = time.perf_counter()
        response = subprocess.run(
            cmd,
            cwd=ROOT,
            check=False,
            input=question + "\n",
            text=True,
            capture_output=True,
            timeout=950,
        )
        end = time.perf_counter()
        if response.returncode:
            raise RuntimeError(response.stderr.strip() or "File client failed")
        yield {
            "policy": policy,
            "file": name,
            "step": stage,
            "expected": answer,
            "sha256": hashlib.sha256((body + "\n" + question).encode()).hexdigest(),
            "checks_s": round(sent - start, 6),
            "command_s": round(end - sent, 6),
            **result(response.stderr, response.stdout),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument(
        "--checkpoints", choices=["tail", "spread", "ends"], default="tail"
    )
    parser.add_argument("--json", action="store_true", help="One JSON record per visit")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint name")
    samples = {
        n: json.loads((ROOT / "samples" / f"{n}.json").read_text()) for n in SIZES
    }
    os.umask(0o077)
    passed = 0
    if not args.json:
        print("Stage  File    Input   Reused  First text   Answer   Match", flush=True)
    with tempfile.TemporaryDirectory() as d:
        for r in exercise(args.name, args.checkpoints, Path(d), samples):
            ok = r["reply"] == r["expected"] and r["finish"] == "stop"
            passed += int(ok)
            if args.json:
                print(json.dumps(r, separators=(",", ":")), flush=True)
            else:
                reply = r["reply"] if re.fullmatch("[0-9]{6}", r["reply"]) else "other"
                print(
                    f"{r['step']:<6}    {r['file']} {r['input']:>8,} {r['reused']:>8,} {r['first_text_ms']:>8,} ms   {reply:>6}   {'yes' if ok else 'no'}",
                    flush=True,
                )
    if not args.json:
        print(f"{passed} of 9 tickets correct. Temporary files removed.")
    return 0 if passed == 9 else 1


if __name__ == "__main__":
    sys.exit(main())
