"""Instrument the planner only in the two private crossover experiment builds."""

import mmap
import os
import stat
import struct
from functools import wraps
from math import prod
from pathlib import Path

# Planner choice, view count, run count, bytes, views sent to the ordered path.
COUNTERS = struct.Struct("<5Q")


def control(root):
    path = root / ".copy-test.bin"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        s = os.fstat(fd)
        if (
            not stat.S_ISREG(s.st_mode)
            or s.st_uid != os.getuid()
            or s.st_nlink != 1
            or s.st_mode & 0o077
            or s.st_size not in (0, COUNTERS.size)
        ):
            raise RuntimeError("Expected a private copy-test control")
        if not s.st_size:
            os.ftruncate(fd, COUNTERS.size)
        return mmap.mmap(fd, COUNTERS.size)
    finally:
        os.close(fd)


def instrument(ordered, stats):
    original = ordered.__wrapped__

    @wraps(ordered)
    def choose(blocks, block_ids):
        mode, count, runs, size, active = COUNTERS.unpack_from(stats)
        planner = ordered if mode else original
        result = planner(blocks, block_ids)
        n = block_ids.shape[1] * prod(blocks.shape[1:]) * blocks.element_size()
        COUNTERS.pack_into(
            stats, 0, mode, count + 1, runs + result.shape[1], size + n, active + mode
        )
        return result

    choose._within_test = True
    return choose


def register():
    from vllm.v1.worker import utils

    ordered = utils._block_copy_runs
    if getattr(ordered, "_within_test", False):
        return
    if not getattr(ordered, "_rake_dense", False):
        raise RuntimeError("Run after registering page_copy")
    stats = control(Path(__file__).resolve().parents[2])
    utils._block_copy_runs = instrument(ordered, stats)
