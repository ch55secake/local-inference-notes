"""Vary MTP width on one already cached 65,536-token document."""

import argparse
import json
from pathlib import Path

from workload import (
    REFERENCE,
    SUFFIX,
    WRITING,
    document,
    messages,
    read_config,
    run_one,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--trial", type=int, default=4187)
    parser.add_argument("--size", type=int, default=65536)
    parser.add_argument("--seven", action="store_true")
    args = parser.parse_args()
    server = read_config(args.name)
    text, _, lines = document(server[0], args.size, args.trial)
    widths = (4, 2, 6, 3, 8, 7) if args.seven else (4, 2, 6, 3, 8)
    with args.out.open("x") as out:
        for i, (key, suffix) in enumerate((*WRITING, ("copy", SUFFIX))):
            for k in widths if i % 2 == 0 else reversed(widths):
                row = run_one(
                    server,
                    f"{args.size}-{key}-{k}",
                    messages(text + suffix),
                    11435 + i,
                    256,
                    0 if key == "copy" else 0.7,
                    REFERENCE if key == "copy" else None,
                    k,
                    kind=key,
                    trial=args.trial,
                    size=args.size,
                    lines=lines,
                )
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
