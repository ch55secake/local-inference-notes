"""Does Qwen find the right function after 32K or 65K of other Python code?"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import patches
from source_trials import archive, collect
from target import arrange
from workload import read_config, run_one, suffix_length

HERE = Path(__file__).resolve().parent
PILOT = ("marked", "separate", "both", "solo")


def second():
    file = HERE.parent / "lookup/tasks.json"
    if not file.is_file():
        file = HERE / "tasks.json"
    for i, r in enumerate(json.loads(file.read_text())):
        code = r["source"]
        if hashlib.sha256(code.encode()).hexdigest() != r["sha256"]:
            raise ValueError(r["name"])
        tail = code.strip("\r\n") + "\n\n" + r["instruction"].strip() + patches.SUFFIX
        yield f"{i + 1:02d}-{r['name']}", tail, r["expected"], 220850 + i


def design(suite):
    if suite == "pilot":
        return (65536,), PILOT, list(patches.tasks())[:6]
    if suite == "follow":
        return (65536,), ("separate",), list(patches.tasks())[6:]
    if suite == "second":
        return (32768, 65536), ("plain", "separate"), list(second())
    raise ValueError(suite)


def cases(suite, files):
    sizes, modes, tasks = design(suite)
    for j, size in enumerate(sizes):
        base = archive(size, files) + "\n\n"
        for i, (name, tail, answer, seed) in enumerate(tasks):
            offset = (i + j) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                turns, hint = arrange(base, tail, mode)
                yield size, i, name, mode, turns, hint, answer, seed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("suite", choices=("pilot", "follow", "second"))
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Choose a simple run name")
    server = read_config(args.name)
    files = json.loads(args.source.read_text()) if args.source else collect()
    with args.out.open("x") as out:
        for size, i, key, mode, turns, hint, answer, seed in cases(args.suite, files):
            extra = {}
            if mode != "solo":
                start = time.perf_counter()
                tokens = suffix_length(server[0], hint)
                elapsed = 1000 * (time.perf_counter() - start)
                if not tokens:
                    raise RuntimeError("No suffix length")
                extra = {"tail_tokens": tokens, "hint_ms": round(elapsed, 4)}
            row = run_one(
                server,
                f"{size}-{key}-{mode}",
                turns,
                seed,
                768,
                0,
                answer,
                6,
                index=i,
                kind=key,
                layout=mode,
                size=size,
                **extra,
            )
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
