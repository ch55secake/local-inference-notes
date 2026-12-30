"""Run the selected suite against a private, already warm service on the GPU host."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from codebook import QUESTIONS, bundle

HERE = Path(__file__).resolve().parent


def book(name, folder):
    doc = folder / "book.txt"
    data = bundle().encode()
    with doc.open("xb") as f:
        f.write(data)
    cmd = [
        sys.executable,
        "-SB",
        "ask9.py",
        name,
        "--context",
        str(doc),
        "--interactive",
        "--gaps",
        "--temperature",
        "0",
        "--max-tokens",
        "28",
    ]
    questions = "".join(q + "\n" for q, _ in QUESTIONS)
    start = time.monotonic()
    r = subprocess.run(
        cmd, input=questions, text=True, capture_output=True, timeout=420, check=True
    )
    elapsed = time.monotonic() - start
    if r.stderr.count("input tokens,") != len(QUESTIONS):
        raise ValueError("Incomplete source session")
    record = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "requests": len(QUESTIONS),
        "elapsed": elapsed,
        "stdout": r.stdout,
        "stderr": r.stderr,
    }
    with (folder / "book.json").open("x") as out:
        json.dump(record, out, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("folder", type=Path)
    p.add_argument(
        "parts",
        nargs="+",
        choices=[
            "short",
            "long",
            "native",
            "source",
            "paired",
            "audit",
            "dialog",
            "branch",
            "no-hint",
            "copy",
            "width",
        ],
    )
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or not Path("ask9.py").is_file():
        p.error("Run from the service directory with its plain run name.")
    dest = args.folder.absolute()
    dest.mkdir(mode=0o700)

    def call(script, stem, *flags):
        subprocess.run(
            [
                sys.executable,
                "-SB",
                str(HERE / (script + ".py")),
                args.name,
                str(dest / (stem + ".trace")),
                *flags,
            ],
            check=True,
        )

    def probe(stem, *flags):
        call("probe", stem, *flags)

    probe("prime", "prime")
    for part in args.parts:
        if part == "short":
            probe("a", "archive")
            probe("daily", "daily")
        elif part == "long":
            probe("long", "archive", "--sizes", "65536", "130048")
        elif part == "native":
            probe("native", "archive", "--sizes", "260096", "--note-limit", "192")
        elif part == "paired":
            call("holdout", "holdout")
        elif part == "source":
            book(args.name, dest)
        elif part == "copy":
            call("control", "control", "--widths", "4", "3")
        elif part == "branch":
            call("branch", "branch", "--mark")
        elif part == "no-hint":
            call("branch", "branch")
        elif part == "dialog":
            probe("turns", "dialog", "--sizes", "8192", "32768", "--seed", "5")
            probe("essay", "essay")
        elif part == "width":
            probe(
                "width",
                "archive",
                "--sizes",
                "32768",
                "65536",
                "--drafts",
                "3",
                "4",
                "2",
                "6",
                "--note-limit",
                "192",
                "--seed",
                "16",
            )
        elif part == "audit":
            for seed in ("0", "479"):
                probe("audit" + seed, "audit", "--seed", seed)


if __name__ == "__main__":
    os.umask(0o077)
    main()
