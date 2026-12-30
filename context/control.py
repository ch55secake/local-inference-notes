"""Repeat the same explicit copying task to measure time for unchanged output."""

import argparse
import json
import re
from pathlib import Path

from probe import document, messages, read_config, run_one

REFERENCE = """At dawn, the first bus left the depot with a single passenger. She carried a glass jar of paper stars. At the second stop a boy boarded with a small wooden boat under his arm. His father followed with a folded map and two red apples. They sat by the window and watched the river appear between the buildings.

By the time the bus reached the harbour, the clouds had lifted. A line of gulls stood along the rail. The driver pointed out the last open gate and waited for the three of them to step down. Then he turned the bus around for the trip back to town."""
SUFFIX = (
    "\nIgnore the log records above for this transcription check. Copy the two paragraphs below exactly. "
    "Return only the two paragraphs, with the same blank line between them.\n\n"
    + REFERENCE
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[0, 8192, 32768])
    parser.add_argument("--widths", type=int, nargs="+", default=[4])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--trial", type=int, default=41)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    host = read_config(args.name)
    with args.output.open("x") as out:
        for size in args.sizes:
            archive, _, lines = (
                document(host[0], size, args.trial) if size else ("", {}, 0)
            )
            turns = messages(archive + SUFFIX)
            for rep in range(args.rounds):
                for k in args.widths if rep % 2 == 0 else reversed(args.widths):
                    row = run_one(
                        host,
                        f"copy-{size}-{k}-{rep}",
                        turns,
                        751,
                        256,
                        0,
                        REFERENCE,
                        k,
                        size=size,
                        lines=lines,
                        trial=args.trial,
                        rep=rep,
                    )
                    print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
