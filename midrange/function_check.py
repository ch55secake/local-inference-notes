"""Repeat 24 fixed edit tasks in each size band using the file-client settings."""

import argparse
import json
import re
from pathlib import Path

import boundary
import choice
import input_trial
from source_trials import archive, cases, collect
from target import arrange
from workload import SIZES, messages, read_config


def plan(size, files):
    base = archive(size, files) + "\n\n"
    _, _, doc, suffix, answer, _ = next(cases(size, files))
    yield "load", messages(doc + suffix), suffix, 751, 24, 0, answer, 4
    for key, prompt, answer, seed in boundary.second():
        turns, tail = arrange(base, prompt, "separate")
        yield key, turns, tail, seed, 768, 0, answer, 6


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        raise ValueError("Invalid endpoint")
    server = read_config(args.name)
    files = json.loads(args.source.read_text()) if args.source else collect()
    with args.out.open("x") as out, input_trial.use_blocks():
        for size in SIZES:
            choice.run(server, out, size, plan(size, files), salt=f"file-edit-{size}")


if __name__ == "__main__":
    main()
