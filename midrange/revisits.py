"""Retain a recoverable prefix of one more file during repeated switching.

All references here are ordinary prefix keys and group numbers. The pool
can still evict any inactive block. No prefix lookup result is overridden.
"""

import os
from dataclasses import dataclass

TRACE = os.getenv("RAKE_TRACE_RETURNS") == "1"


@dataclass
class File:
    key: object
    full: list
    partial: list
    pages: int
    returned: bool


def identify(request, stride):
    keys = request.block_hashes
    if len(keys) >= stride:
        return keys[stride - 1]


def save(pool, request, path, page, stride):
    key = identify(request, stride)
    if key is None or not path:
        return
    _, full = path
    if not full or len(full[0][1]) != 1 or len(full[-1][1]) != 3:
        return
    attention, recurrent = full[0][1], full[-1][1]
    pages = (request.num_prompt_tokens + page - 1) // page
    keys = request.block_hashes
    # Pick a real interior state at or before three fifths of the file.
    # Reserve room for active speculation and the shorter of two older files.
    partial = []
    for p in range(3 * pages // 5, 0, -1):
        boundary = keys[p * stride - 1]
        if pool.get_cached_block(boundary, recurrent):
            partial = [(keys[i * stride - 1], attention) for i in range(1, p + 1)]
            partial.append((boundary, recurrent))
            break
    former = getattr(pool, "_rake_files", [])
    returned = any(f.key == key and (i > 0 or f.returned) for i, f in enumerate(former))
    current = File(key, full, partial, pages, returned)
    pool._rake_files = [current] + [f for f in former if f.key != key][:2]
    if TRACE:
        print(
            "Prior paths saved",
            pages,
            max(0, len(partial) - 1),
            int(returned),
            pool.num_gpu_blocks,
            flush=True,
        )


def promote_return(pool, request, path, stride, promote):
    files = getattr(pool, "_rake_files", [])
    key = identify(request, stride)
    if not files or key is None or files[0].key == key or files[0].full is not path:
        return promote(pool, path)
    others = [f for f in files if f.key != key][:2]
    returning = any(f.key == key for f in files)
    if len(others) == 2 and (returning or all(f.returned for f in others)):
        smaller, larger = sorted(others, key=lambda f: f.pages)
        moved = promote(pool, larger.partial) if larger.partial else 0
        if TRACE:
            print(
                "Prior paths promoted", smaller.pages, larger.pages, moved, flush=True
            )
        if moved:
            # Promote the shorter complete path last. If it has already
            # disappeared, use the ordinary most recent path.
            return promote(pool, smaller.full) or promote(pool, path)
    # Anticipate one possible later switch while the full path is available.
    # Only the extra recurrent state needs an additional touch here.
    if files[0].partial:
        promote(pool, files[0].partial[-1:])
    return promote(pool, path)
