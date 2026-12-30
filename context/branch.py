"""Do different user questions, corrections and independent files reuse the right history?"""

import argparse
import json
from pathlib import Path

from dialog import suffix_length
from probe import document, messages, question, read_config, run_one


def sequence(text, keys, repeat):
    """Change the question first, and then change the middle of the document."""
    old = keys["willow"]
    new = str(100000 + (int(old) + 123457) % 900000)
    fixed = text.replace("number " + old + ".", "number " + new + ".")
    if fixed == text or new in text or old in fixed:
        raise ValueError("Non-unique fixture")
    note = " The entries belong to the same month. " * repeat
    yield "read", text + note + question("willow"), old
    yield "another", text + question("amber"), keys["amber"]
    yield "later", text + question("harbour"), keys["harbour"]
    yield "revised", fixed + question("willow"), new
    yield "original", text + question("willow"), old


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[3456, 3464, 3671, 3968]
    )
    parser.add_argument("--suffixes", type=int, nargs="+", default=[0, 12, 69])
    parser.add_argument("--hint", action="store_true")
    parser.add_argument("--mark", action="store_true")
    args = parser.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("Use a plain run name")
    server = read_config(args.name)
    with args.output.open("x") as out:
        for size in args.sizes:
            for repeat in args.suffixes:
                trial = 1000 + repeat
                text, keys, lines = document(server[0], size, trial)
                for kind, prompt, expected in sequence(text, keys, repeat):
                    import time

                    start = time.perf_counter()
                    hint = (
                        suffix_length(server[0], prompt[len(text) :])
                        if args.mark
                        else None
                    )
                    measure_ms = 1000 * (time.perf_counter() - start)
                    row = run_one(
                        server,
                        f"{size}-{repeat}-{kind}",
                        messages(prompt),
                        751,
                        24,
                        0,
                        expected,
                        4,
                        hint=size - 40 if args.hint else None,
                        tail_tokens=hint,
                        hint_ms=round(measure_ms, 4) if args.mark else 0,
                        trial=trial,
                        lines=lines,
                        size=size,
                        suffix=repeat,
                        kind=kind,
                    )
                    print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
