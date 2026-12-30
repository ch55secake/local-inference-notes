"""Prepare both eight-token trials for one engine load, without answer keys."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import deck

HERE = Path(__file__).resolve().parent


def stage(dest, sampling=False):
    deck.stage.stage(dest, 40960, "english")
    records, _, _ = deck.load()
    (dest / "lookup.json").write_text(json.dumps(records, indent=1) + "\n")
    for name in ("trial.py", "selector.py"):
        shutil.copyfile(HERE / name, dest / name)
    shutil.copyfile(HERE.parent / "rtx3060/rake_align.py", dest / "rake_align.py")
    if sampling:
        scripts = HERE.parent / "sampling"
        shutil.copyfile(scripts / "sampler_trial.py", dest / "sampler_trial.py")
        shutil.copyfile(scripts / "prompts.json", dest / "writing.json")
    deck.stage.replace(dest / "run.sh", '/python" engine.py ', '/python" trial.py ')
    sums = dest / "SHA256SUMS"
    sums.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest).as_posix()}\n"
            for p in sorted(dest.rglob("*"))
            if p.is_file() and p != sums
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--sampling", action="store_true")
    args = p.parse_args()
    stage(args.dest, args.sampling)
