"""Time the standalone file tool, including Python startup and UTF-8 output."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import arrange_trial
import pack_context
import source_trials

HERE = Path(__file__).resolve().parent
METHODS = ("plain", "active", "front", "end", "both")


def plan():
    for band, size in enumerate(source_trials.SIZES):
        for step in range(len(METHODS)):
            offset = (step + band) % len(METHODS)
            for mode in METHODS[offset:] + METHODS[:offset]:
                active = arrange_trial.ACTIVE if mode in ("active", "both") else ()
                index = {"front": "front", "end": "end", "both": "end"}.get(
                    mode, "none"
                )
                options = [flag for name in active for flag in ("--active", name)]
                if index != "none":
                    options.extend(("--python-index", index))
                yield size, step, mode, active, index, options


def sha(text):
    return hashlib.sha256(text).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    src = HERE / "source.json"
    files = json.loads(src.read_bytes()) if src.exists() else source_trials.collect()
    script = HERE / "pack_context.py"
    guard = sha(script.read_bytes())
    with tempfile.TemporaryDirectory() as directory, args.output.open("x") as out:
        root = Path(directory)
        for path in {p for paths in source_trials.FILES.values() for p in paths}:
            f = root / pack_context.name_for(path)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(files[path].encode())
        for size, step, mode, active, index, options in plan():
            paths = source_trials.FILES[str(size)]
            target = root / "attachment.txt"
            start = time.perf_counter()
            with target.open("wb") as stream:
                # A timeout on Python 3.12's wait() would poll with backoff.
                # Bound the complete experiment externally instead.
                subprocess.run(
                    [sys.executable, "-SB", str(script), *options, "--", *paths],
                    cwd=root,
                    stdout=stream,
                    check=True,
                )
            elapsed = time.perf_counter() - start
            content = target.read_bytes()
            expected = pack_context.render(
                paths, active, files.__getitem__, index=index
            )
            if expected.encode() != content:
                raise ValueError("Attachment differs from the requested order")
            print(
                json.dumps(
                    {
                        "size": size,
                        "round": step,
                        "mode": mode,
                        "start": start,
                        "elapsed": elapsed,
                        "bytes": len(content),
                        "sha256": sha(content),
                        "tool_sha256": guard,
                    }
                ),
                file=out,
                flush=True,
            )


if __name__ == "__main__":
    main()
