"""Ask the same questions with and without a fixed list of Python declarations."""

import argparse
import json
import os
import re
import tempfile
import time
from pathlib import Path

import mixed_commands as mixed
import pack_context
import recheck_trial
import repeat_query
import source_trials

POSITIONS = ("none", "front", "end")


def questions(files):
    """Use every remaining eligible (file, function) pair exactly once."""
    raw = {n: source_trials.archive(n, files) for n in mixed.SIZES}
    previous = dict(recheck_trial.selection(raw))
    seen = set().union(*previous.values())
    candidates = {
        n: set(recheck_trial.candidates(text)) - seen for n, text in raw.items()
    }
    if len(set.union(*candidates.values())) != 36:
        raise ValueError(
            "Expected 36 additional functions across the project snapshots"
        )
    for i, n in enumerate(mixed.SIZES):
        later = set().union(*(candidates[t] for t in mixed.SIZES[i + 1 :]))
        # Give priority to functions unavailable at a larger size.
        ranked = sorted(
            candidates[n] - seen,
            key=lambda x: (x in later, mixed.digest(f"index-{n}/{x[0]}/{x[1]}")),
        )
        selected = ranked[:12]
        if len(selected) != 12:
            raise ValueError("Expected twelve new functions")
        seen.update(selected)
        yield (
            n,
            [
                (kind, pair)
                for a, b in zip(previous[n], selected, strict=True)
                for kind, pair in (("previous", a), ("new", b))
            ],
        )


def plan(files):
    for band, (size, tasks) in enumerate(questions(files)):
        original = source_trials.archive(size, files)
        for position in POSITIONS[band:] + POSITIONS[:band]:
            group = f"index-{size}-{position}"
            paths = source_trials.FILES[str(size)]
            archive = pack_context.render(
                paths,
                [],
                files.__getitem__,
                index=position,
                header=original.split("\n=== ", 1)[0],
            )
            if position == "none" and archive != original:
                raise ValueError("The baseline should be the entire original archive")
            for turn, (subset, (path, name)) in enumerate([("open", ("", "")), *tasks]):
                if turn:
                    prompt, want = mixed.ask_parameter(original, path, name)
                else:
                    prompt, want = "Reply only with OK.", "OK"
                yield (
                    {
                        "case": f"{group}-{turn}",
                        "size": size,
                        "slot": band,
                        "turn": turn,
                        "role": "query",
                        "path": path,
                        "subject": name,
                        "group": group,
                        "position": position,
                        "subset": subset,
                        "raw": False,
                        "preload": False,
                    },
                    archive,
                    prompt,
                    want,
                )


def run(schedule, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid server name")
    os.umask(0o077)
    source = Path(__file__).with_name("source.json")
    files = (
        json.loads(source.read_bytes()) if source.exists() else source_trials.collect()
    )
    with tempfile.TemporaryDirectory(dir=".") as d, args.out.open("x") as f:
        path = Path(d) / "project.txt"
        for row, archive, payload, want in schedule(files):
            start = time.perf_counter()
            if not row["turn"]:
                path.write_bytes(archive.encode())
            receipt = repeat_query.measure(args.name, row, path, archive, payload, None)
            receipt["file_written_from"] = start
            print(json.dumps(receipt, separators=(",", ":")), file=f, flush=True)
            reply = repeat_query.score(row, receipt, want)
            print(
                row["case"],
                row["subject"],
                reply["input"],
                reply["reused"],
                reply["first_text_ms"],
                reply["exact"],
                flush=True,
            )


if __name__ == "__main__":
    run(plan, __doc__)
