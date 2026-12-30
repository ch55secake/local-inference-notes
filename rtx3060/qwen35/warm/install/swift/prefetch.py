"""Hint a bounded set of vLLM library ranges while Python imports modules."""

import json
import os
import stat
import sys
import time
from pathlib import Path

from read_ahead import available


def advise(root, plan, parent, *, limit=432 << 20, max_seconds=12):
    started = time.monotonic()
    total = 0
    for item in plan:
        path = root / item["name"]
        if ".so" not in path.name or path.is_symlink():
            continue
        try:
            if not path.resolve(strict=True).is_relative_to(root):
                continue
            f = path.open("rb", buffering=0)
        except OSError:
            continue
        with f:
            fd = f.fileno()
            st = os.fstat(fd)
            if st.st_size != item["size"] or not stat.S_ISREG(st.st_mode):
                continue
            for start, length in item["ranges"]:
                if (
                    os.getppid() != parent
                    or time.monotonic() - started > max_seconds
                    or available() < (5 << 30)
                ):
                    return total
                length = min(length, st.st_size - start, limit - total)
                if start < 0 or length <= 0:
                    continue
                os.posix_fadvise(fd, start, length, os.POSIX_FADV_WILLNEED)
                total += length
                if total >= limit:
                    return total
    return total


if __name__ == "__main__":
    try:
        root = Path(".venv/lib/python3.12/site-packages").resolve(strict=True)
        if available() >= (6 << 30):
            plan = json.loads(Path(__file__).with_name("libraries.json").read_text())
            start = time.monotonic()
            count = advise(root, plan, int(sys.argv[1]))
            print(
                f"Library hints {count / 2**20:.1f} MiB in {time.monotonic() - start:.2f} s.",
                flush=True,
            )
        else:
            print("Skipped library hints under memory pressure.", flush=True)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        print("Library read-ahead unavailable.", flush=True)
