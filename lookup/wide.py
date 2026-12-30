"""Build the longer GPU comparison from the frozen original-head driver.

Use the same scheduler override, clock, allocation checks, proposal hooks and
weight inspection. Only the deck, widths and capacity settings change.
"""

import argparse
import hashlib
import inspect
import json
import shutil
from pathlib import Path

import deck
import original
import stage_original
import transfer

HERE = Path(__file__).resolve().parent
GROUPS = ("transfer", "unseen", "new-edits")
REPEATS = 2
MAX_LEN = 1600
FIRST_ATTEMPT = {23: (1080, 0.415), 31: (1408, 0.415)}
RESOURCES = {19: (1300, 0.415)}


def arms(maximum):
    return [
        ("native", 15),
        ("native", maximum),
        ("weighted", 15),
        ("weighted", maximum),
    ]


def load():
    records, inputs, refs = deck.load()
    fresh, new_inputs, new_refs = transfer.load()
    assert not set(inputs) & new_inputs.keys()
    all_inputs = inputs | new_inputs
    assert all(
        len(all_inputs[r["case"]]) + r["cap"] + max(RESOURCES) + 1 <= MAX_LEN
        for r in fresh + records
        if r["group"] in GROUPS
    )
    return fresh + records, all_inputs, refs | new_refs


def stage(dest, *, first_attempt=False):
    stage_original.stage(dest)
    rows, _, _ = load()
    # Include one earlier editing example for warmup. The rest of that
    # earlier panel is absent from the new stage.
    primer = next(i for i in rows if i["group"] == "edits")
    scheduled = [item for item in rows if item["group"] in GROUPS]
    assert len(scheduled) == 64
    (dest / "prompts.json").write_text(
        json.dumps([primer] + scheduled, indent=1) + "\n"
    )
    source = dest / "original.py"
    update = deck.stage.replace
    update(source, "MAX_LEN = 1536", f"MAX_LEN = {MAX_LEN}")
    update(source, 'GROUPS = ("unseen", "new-edits")', f"GROUPS = {GROUPS!r}")
    old = next(
        line
        for line in source.read_text().splitlines()
        if line.startswith("RESOURCES =")
    )
    settings = FIRST_ATTEMPT if first_attempt else RESOURCES
    update(source, old, f"RESOURCES = {settings!r}")
    update(source, inspect.getsource(original.arms), inspect.getsource(arms))
    update(source, "default=15)", f"default={max(settings)})")
    update(source, "len(jobs) == 96", "len(jobs) == 128")
    # Add a streaming callback for the exported console. Measurements leave
    # the callback unset. Exercise the console only *after* the last pair.
    update(
        source,
        "def measure(self, engine, number, item, setting):",
        "def measure(self, engine, number, item, setting, emit=None):",
    )
    update(
        source,
        "lab.measure(engine, self, number, item, *setting)",
        "lab.measure(engine, self, number, item, *setting, emit=emit)",
    )
    update(
        source,
        '\n\nif __name__ == "__main__":',
        '\n    import editor\n    editor.check(engine, switch, number)\n\n\nif __name__ == "__main__":',
    )
    shutil.copyfile(HERE / "editor.py", dest / "editor.py")
    shutil.copyfile(deck.V / "terminal.py", dest / "terminal.py")
    compile(source.read_text(), "original.py", "exec")
    sums = dest / "SHA256SUMS"
    sums.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in sorted(dest.iterdir())
            if p != sums
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--first-attempt",
        action="store_true",
        help="Reconstruct the stage that failed capacity planning.",
    )
    args = p.parse_args()
    stage(args.dest, first_attempt=args.first_attempt)
