"""Build a single source bundle from 18 real Python files in this checkout."""

import argparse
import hashlib
import json
from pathlib import Path

QWEN = Path(__file__).resolve().parents[1] / "rtx3060/qwen35"
FILES = (
    "warm/messages.py",
    "warm/sample.py",
    "warm/prefill.py",
    "warm/trial.py",
    "warm/track.py",
    "warm/run.py",
    "stride/bench.py",
    "stride/analyse.py",
    "stride/placement.py",
    "stride/window.py",
    "stride/options.py",
    "stride/addon.py",
    "stride/concurrent_chat.py",
    "stride/stage.py",
    "stride/lengths.py",
    "stride/startup_read.py",
    "stride/combined.py",
    "stride/frontier.py",
)
QUESTIONS = (
    (
        "What is the default value of the timeout argument in warm/messages.py's request function? Only the integer.",
        "120",
    ),
    ("In stride/placement.py, how many tuples are in ARMS? Only the integer.", "4"),
    (
        "In stride/combined.py, what decorator is immediately above observations? Return the decorator including the @ sign, no backticks.",
        "@lru_cache",
    ),
    (
        "In warm/trial.py, what file in each PID directory does proc read for run and wait times? Only the bare filename.",
        "schedstat",
    ),
    (
        "In stride/analyse.py, what is the default value of draws for paired_gain? Only the integer.",
        "5000",
    ),
    (
        "What CSV filename does stride/frontier.py write? Only the filename.",
        "frontier.csv",
    ),
    (
        "Which function in warm/prefill.py builds an input of a target token length? Only the function name without parentheses.",
        "sized",
    ),
    (
        "In stride/concurrent_chat.py, which JSON filename does the plan function read? Only the filename.",
        "contrast.json",
    ),
    (
        "What is the name of the last function defined in stride/addon.py? Return only its name without parentheses.",
        "build",
    ),
)


def bundle():
    return (
        "Python source archive. Each file starts with a line giving its path.\n"
        + "".join(f"\n=== {f} ===\n{(QWEN / f).read_text()}" for f in FILES)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    data = bundle().encode()
    with opts.out.open("xb") as out:
        out.write(data)
    print(hashlib.sha256(data).hexdigest(), len(data), len(FILES))
    print(json.dumps(QUESTIONS))


if __name__ == "__main__":
    main()
