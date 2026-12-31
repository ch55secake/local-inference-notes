"""Replay 24 instruction-last function edits after loading a Python archive."""

import argparse
import json
import re
import time
from pathlib import Path

from source_trials import archive, collect
from workload import messages, read_config, run_one, suffix_length

HERE = Path(__file__).resolve().parent
SUFFIX = (
    " Return the entire edited Python function exactly, including its signature and any comments."
    " Keep all other text, blank lines and indentation unchanged. No code fences or prose."
)


def tasks():
    path = HERE.parent / "rtx3060/qwen35/stride/placement.json"
    if not path.is_file():
        path = HERE / "placement.json"
    for i, (name, instruction, code, changes) in enumerate(
        json.loads(path.read_text())
    ):
        target = code
        for old, new in changes:
            if old not in target:
                raise ValueError(name)
            target = target.replace(old, new)
        tail = code.strip("\r\n") + "\n\n" + instruction.strip() + SUFFIX
        yield name, tail, target, 964800 + i


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--widths", type=int, nargs="+", default=(4, 6, 8))
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint")
    sources = json.loads(args.source.read_text()) if args.source else collect()
    text = archive(65536, sources) + "\n\n"
    server = read_config(args.name)
    with args.out.open("x") as out:
        for i, (name, tail, expected, seed) in enumerate(tasks()):
            offset = i % len(args.widths)
            order = args.widths[offset:] + args.widths[:offset]
            for ordinal, k in enumerate(order):
                start = time.perf_counter()
                tokens = suffix_length(server[0], tail)
                elapsed = 1000 * (time.perf_counter() - start)
                row = run_one(
                    server,
                    f"{name}-{k}",
                    messages(text + tail),
                    seed,
                    768,
                    0,
                    expected,
                    k,
                    index=i,
                    kind=name,
                    ordinal=ordinal,
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
