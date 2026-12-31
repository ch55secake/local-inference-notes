"""Copy complete transposed cache pages as one contiguous span per page.

Only the order in which vLLM enumerates source and destination offsets changes.
The page axis, block IDs, offsets in storage, element sizes, stream, kernel,
and dependency checks all remain vLLM's. Scope is one private service process.
"""

import json
import os
from functools import wraps
from importlib.metadata import version
from inspect import signature
from math import prod


def order(shape, strides):
    """Return a permutation only for a provably dense, disjoint page."""
    if (
        len(shape) < 3
        or len(shape) != len(strides)
        or min(shape) < 1
        or min(strides) <= 0
        or strides[0] < prod(shape[1:])
    ):
        return None
    axes = sorted(range(1, len(shape)), key=lambda i: -strides[i])
    size = 1
    for i in reversed(axes):
        if shape[i] > 1 and strides[i] != size:
            return None
        size *= shape[i]
    if axes == list(range(1, len(shape))):
        return None
    return (0, *axes)


def dense(blocks):
    axes = order(blocks.shape, blocks.stride())
    return blocks if axes is None else blocks.permute(axes)


def runs_per_page(shape, strides):
    packed = 1
    for n, stride in reversed(list(zip(shape[1:], strides[1:], strict=True))):
        if n != 1 and stride != packed:
            break
        packed *= n
    return prod(shape[1:]) // packed


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Page copies need vLLM 0.36.0")
    from vllm.v1.worker import utils

    original = utils._block_copy_runs
    if getattr(original, "_rake_dense", False):
        return
    if tuple(signature(original).parameters) != ("blocks", "block_ids"):
        raise RuntimeError("Unexpected copy planner")
    capture = os.environ.get("RAKE_TRACE_COPIES") == "1"
    details = []

    @wraps(original)
    def ordered(blocks, block_ids):
        view = dense(blocks)
        result = original(view, block_ids)
        if capture:
            details.append(
                {
                    "shape": list(blocks.shape[1:]),
                    "strides": list(blocks.stride()[1:]),
                    "pitch": blocks.stride(0),
                    "bytes": blocks.element_size(),
                    "copies": block_ids.shape[1],
                    "before": runs_per_page(blocks.shape, blocks.stride())
                    * block_ids.shape[1],
                    "after": result.shape[1],
                }
            )
        return result

    ordered._rake_dense = True
    utils._block_copy_runs = ordered
    if capture:
        kernel = utils._copy_runs_kernel

        class FirstGrid:
            def __getitem__(self, grid):
                nonlocal capture
                capture = False
                utils._copy_runs_kernel = kernel
                print(
                    "Cache copy grid "
                    + json.dumps(
                        {"grid": list(grid), "views": details},
                        default=int,
                        separators=(",", ":"),
                    ),
                    flush=True,
                )
                details.clear()
                return kernel[grid]

        utils._copy_runs_kernel = FirstGrid()
