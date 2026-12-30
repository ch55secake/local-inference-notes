"""Reproduce first use without touching the live Triton cache or OS page cache."""

import argparse
import json
import re
import shutil
import time
from pathlib import Path

NAMES = {
    "_compute_cumulative_log_p_kernel",
    "_compute_local_logits_stats_kernel",
    "_rejection_kernel",
    "_resample_kernel",
    "_penalties_kernel",
    "_temperature_kernel",
}


def prepare(tag):
    src = Path("engine-cache/triton").resolve(strict=True)
    dest = Path("work", tag + "-compiler").resolve()
    if dest.is_relative_to(src) or dest.exists() or src.is_relative_to(dest):
        raise ValueError("Need a fresh separate cache")
    dest.mkdir(mode=0o700)
    dropped = []
    count = 0
    for group in sorted(src.glob("*/__grp__*.json")):
        assert (
            group.is_file() and not group.is_symlink() and not group.parent.is_symlink()
        )
        name = group.stem.removeprefix("__grp__")
        if name in NAMES:
            dropped.append(name)
            continue
        folder = dest / group.parent.name
        folder.mkdir(mode=0o700, exist_ok=True)
        data = json.loads(group.read_text())
        for key, filename in data["child_paths"].items():
            path = Path(filename)
            assert (
                path == group.parent / key
                and path.parent == group.parent
                and not path.is_symlink()
            )
            shutil.copyfile(path, folder / key)
            data["child_paths"][key] = str(folder / key)
        (folder / group.name).write_text(json.dumps(data))
        count += 1
    assert len(dropped) >= 5
    print(len(dropped), "withheld, kept", count)
    with Path(tag + "omit.report").open("x") as fp:
        print(
            json.dumps({"dropped": dropped, "retained": count, "time": time.time()}),
            file=fp,
        )


def snapshot(tag, phase):
    folder = Path("work", tag + "-compiler")
    found = [
        {"kernel": p.stem.removeprefix("__grp__"), "time": p.stat().st_mtime}
        for p in sorted(folder.glob("*/__grp__*.json"))
    ]
    print(phase, len(found))
    with Path(tag + phase + ".report").open("x") as fp:
        print(json.dumps({"groups": found, "time": time.time()}), file=fp)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("phase", choices=["prepare", "ready", "after"])
    args = p.parse_args()
    assert re.fullmatch("[a-z0-9]+", args.name)
    if args.phase == "prepare":
        prepare(args.name)
    else:
        snapshot(args.name, args.phase)
