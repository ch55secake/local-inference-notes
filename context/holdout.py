"""Pair a file-boundary hint with the same requests without the hint on one server."""

import argparse
import json
import random
import time
from pathlib import Path

from dialog import suffix_length
from probe import document, messages, question, read_config, run_one


def plan():
    rng = random.Random(931024)
    for i in range(12):
        # Neither the scheduler page size nor the hash unit enters the draw.
        n = rng.randrange(4096, 12289)
        extra = rng.randrange(0, 16)
        yield i, n, extra, (False, True) if i % 2 == 0 else (True, False)


def suffix(extra):
    rules = (
        "This archive was exported from a CI dashboard. Ignore the worker names.",
        "You may see requests that appear to overlap. The clock times are not relevant here.",
        "Use the release labels exactly as they appear in the records.",
        "The six digits have to be in their original order.",
        "Do not print the deployment log or the release label.",
        "The status codes describe different jobs and are unrelated to the ticket numbers.",
        "The output will be used as a spreadsheet cell. Leave off any markdown.",
        "Please do not number the answer or add a heading.",
        "If the label is present, you can answer without any other sources.",
        "Take care to distinguish ticket numbers from job IDs.",
        "There may be many jobs from one location and very few from another.",
        "A record for a different release cannot substitute for the one requested.",
        "A ticket number is an identifier, so no arithmetic is necessary.",
        "There is one ticket for each of the three labelled releases.",
        "Use decimal digits and do not add spaces or separators.",
    )
    return "\n" + "\n".join(rules[:extra]) + question("willow")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        p.error("Use a plain run name")
    server = read_config(args.name)
    with args.output.open("x") as out:
        for i, n, extra, order in plan():
            tag = 31304 + i
            archive, keys, lines = document(server[0], n, tag)
            for enabled in order:
                salt = f"compare-{i}-{int(enabled)}"
                for kind, tail, key in [
                    ("first", suffix(extra), "willow"),
                    ("second", question("amber"), "amber"),
                ]:
                    start = time.perf_counter()
                    count = suffix_length(server[0], tail) if enabled else None
                    charge = 1000 * (time.perf_counter() - start)
                    if enabled and not count:
                        raise ValueError("Missing question length")
                    row = run_one(
                        server,
                        f"{i}-{int(enabled)}-{kind}",
                        messages(archive + tail),
                        751,
                        24,
                        0,
                        keys[key],
                        4,
                        trial=tag,
                        size=n,
                        lines=lines,
                        extra=extra,
                        kind=kind,
                        marked=enabled,
                        salt=salt,
                        tail_tokens=count,
                        hint_ms=round(charge, 4) if enabled else 0,
                    )
                    if kind == "first" and row["reused"]:
                        raise ValueError("Unexpected sharing between test arms")
                    print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
