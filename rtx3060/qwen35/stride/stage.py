"""Prepare only a private copy of the previous server and measurements."""

import argparse
import json
import shutil
from pathlib import Path

from options import add_options
from window import LONG, SCHEDULE

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "warm"


def replace(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise RuntimeError(f"Unexpected source in {path}")
    path.write_text(s.replace(old, new))


def stage(dest, base=BASE, longer=False):
    schedule = LONG if longer else SCHEDULE
    shutil.copytree(base / "install", dest)
    if longer:
        add_options(dest, replace)
    plugin = dest / "swift/rake_swift"
    shutil.copy2(HERE / "window.py", plugin)
    replace(
        plugin / "__init__.py",
        "    shared_mtp.register()",
        "    from . import window\n    window.register()\n    shared_mtp.register()",
    )
    replace(
        dest / "swift/launch.sh",
        '"num_speculative_tokens":4,',
        f'"num_speculative_tokens":{schedule[0][2]},"num_speculative_tokens_per_batch_size":'
        + json.dumps(schedule, separators=(",", ":"))
        + ",",
    )
    for name in (
        "startup",
        "track",
        "messages",
        "sample",
        "prefill",
        "trial",
        "run",
        "tasks",
        "outside",
        "audit_tasks",
    ):
        shutil.copy2(base / (name + ".py"), dest)
    for file in ("prompts.json", "heldout.json"):
        shutil.copy2(base / file, dest)
    for file in (
        "bench.py",
        "edits.py",
        "cases.json",
        "contrast.json",
        "fiction.json",
        "patches.json",
        "updates.json",
        "fresh.json",
        "placement.json",
        "placement.py",
        "start.sh",
        "measure.sh",
        "capture.py",
        "client_check.py",
        "options.py",
        "lengths.py",
        "concurrent_chat.py",
    ):
        shutil.copy2(HERE / file, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--longer", action="store_true")
    args = parser.parse_args()
    stage(args.destination, longer=args.longer)
