"""Test the order of the code and its instruction at two fixed draft lengths."""

import contextlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = ("patches", "updates", "placement")
# A balanced Latin square. Every condition precedes every other exactly once.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
ARMS = (("first", 4), ("first", 6), ("last", 4), ("last", 6))


def plan():
    from bench import deck

    for name in SETS:
        for i, (case, text, seed, limit, expected) in enumerate(deck(name)):
            instruction, source = text.split("\n\n", 1)
            if not source.startswith("def ") or not instruction.endswith("prose."):
                raise ValueError("Unexpected prompt format")
            for ordinal, slot in enumerate(ORDERS[i % 4]):
                placement, k = ARMS[slot]
                yield {
                    "suite": name + "-" + placement,
                    "case": case,
                    "rep": 0,
                    "k": k,
                    "ordinal": ordinal,
                    "text": text
                    if placement == "first"
                    else source + "\n\n" + instruction,
                    "temperature": 0,
                    "seed": seed,
                    "cap": limit,
                    "expected": expected,
                }


def live():
    from track import read_config

    from bench import measure

    host = read_config("look")
    with (HERE / "position.trace").open("x") as out:
        for row in plan():
            r = measure(host, row)
            print(
                json.dumps(r, separators=(",", ":"), ensure_ascii=False),
                file=out,
                flush=True,
            )


def planned():
    sys.path.append(str(HERE.parent / "warm"))
    try:
        with contextlib.chdir(HERE):
            return list(plan())
    finally:
        sys.path.pop()


def load():
    from audit import check_complete

    data = list(
        map(json.loads, (HERE / "data/position.trace").read_text().splitlines())
    )
    check_complete(data, planned())
    return data


if __name__ == "__main__":
    if sys.argv[1:] == ["--live"]:
        live()
    elif len(sys.argv) == 1:
        print(len(load()))
    else:
        raise SystemExit("Use --live from the private instance only.")
