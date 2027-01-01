"""Alternate two differently ordered 65K archives on a single running service."""

import argparse
import json
import os
import re
import tempfile
from pathlib import Path

import mixed_commands as mixed
import repeat_query


def reorder(archive):
    marker = "\n=== "
    header, *sections = archive.split(marker)
    if len(sections) < 4:
        raise ValueError("Expected the full project archive")
    start = len(sections) // 2
    return marker.join([header, *sections[start:], *sections[:start]])


def plan():
    for spec in mixed.schedule():
        if spec["size"] != 65536:
            continue
        yield {
            **spec,
            "group": f"rotated-{spec['slot']}",
            "case": spec["case"].replace("mix-", "rotated-"),
            "task": spec["task"] - 4,
            "raw": False,
            "preload": False,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid name")
    os.umask(0o077)
    projects = Path("samples")
    changes = json.loads((projects / "changes.json").read_bytes())
    first = projects / "project-65536.txt"
    original = first.read_text(encoding="utf-8")
    archives = (original, reorder(original))
    with tempfile.TemporaryDirectory(dir=".") as d, args.out.open("x") as f:
        paths = (first, Path(d) / "rotated.txt")
        paths[1].write_text(archives[1], encoding="utf-8")
        for row in plan():
            slot = row["slot"]
            payload, edit, want = mixed.inputs(row, archives[slot], changes)
            receipt = repeat_query.measure(
                args.name, row, paths[slot], archives[slot], payload, edit
            )
            print(json.dumps(receipt, separators=(",", ":")), file=f, flush=True)
            result = mixed.score(row, receipt, want)
            print(
                row["case"],
                result["input"],
                result["reused"],
                result["first_text_ms"],
                result["exact"],
                flush=True,
            )


if __name__ == "__main__":
    main()
