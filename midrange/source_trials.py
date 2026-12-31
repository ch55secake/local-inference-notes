"""Ask about three defaults before, during and after editing Python source."""

import argparse
import json
import re
import time
from pathlib import Path

from workload import SIZES, count, messages, read_config, run_one, suffix_length

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "layouts.json").read_text())
FIELDS = (
    ("warm/messages.py", "request", "timeout", "120", "283", "late"),
    ("stride/analyse.py", "paired_gain", "draws", "5000", "8274", "middle"),
    ("warm/track.py", "take", "limit", "1536", "1762", "early"),
)


def collect():
    paths = {p for layout in FILES.values() for p in layout}
    return {p: (HERE.parent / p).read_text() for p in sorted(paths)}


def archive(size, sources):
    parts = [f"Python source snapshot {size}. Each file begins with its path.\n"]
    for path in FILES[str(size)]:
        parts.append(f"\n=== {path} ===\n{sources[path]}")
    return "".join(parts)


def cases(size, sources):
    original = archive(size, sources)
    for name, function, arg, old, new, label in FIELDS:
        path = "rtx3060/qwen35/" + name
        code = sources[path]
        match = re.search(rf"^def {function}\(.*?\b{arg}=({old})\b", code, re.MULTILINE)
        if not match or original.count(code) != 1:
            raise ValueError(f"Unexpected definition in {path}")
        start = original.index(code) + match.start(1)
        edited = original[:start] + new + original[start + len(old) :]
        suffix = (
            f"\nIn {path}, what is the default value of the {arg} argument "
            f"to the {function} function? Return only the integer."
        )
        for phase, text, expected in (
            ("before", original, old),
            ("edit", edited, new),
            ("restore", original, old),
        ):
            yield label, phase, text, suffix, expected, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = parser.parse_args()
    if not args.name:
        with args.out.open("x") as out:
            json.dump(collect(), out)
        return
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    sources = json.loads(args.source.read_text()) if args.source else collect()
    server = read_config(args.name)
    template = count(server[0], "")
    with args.out.open("x") as out:
        for size in args.sizes:
            for label, phase, text, suffix, expected, pos in cases(size, sources):
                if phase == "before":
                    prefix = count(server[0], text[:pos]) - template
                t = time.perf_counter()
                tokens = suffix_length(server[0], suffix)
                elapsed = 1000 * (time.perf_counter() - t)
                if not tokens:
                    raise RuntimeError("Missing suffix length")
                row = run_one(
                    server,
                    f"{size}-{label}-{phase}",
                    messages(text + suffix),
                    751,
                    24,
                    0,
                    expected,
                    4,
                    kind=label,
                    phase=phase,
                    size=size,
                    prefix=prefix,
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
