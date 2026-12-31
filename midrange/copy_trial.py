"""Replay a single measured vLLM 0.36.0 copy on random, disjoint CUDA buffers.

Inputs are first-copy shape records only. No cache values or weights are needed.
Time the complete host call with a synchronized GPU before and after each trial.
"""

import argparse
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from page_copy import dense
from vllm.v1.worker import utils


def geometry(runs):
    bits = int(np.bitwise_or.reduce(runs, axis=None))
    width = min(8, bits & -bits)
    tile = 4096 * width
    useful = (runs[2] + tile - 1) // tile
    return {
        "runs": int(runs.shape[1]),
        "tiles": int(useful.max()),
        "useful": int(useful.sum()),
        "bytes": int(runs[2].sum()),
        "word": width,
    }


def spans(runs):
    """Canonicalize each address mapping, independently of run boundaries."""
    previous = None
    for src, dst, length in sorted(runs.T.tolist()):
        if previous:
            a, b, n = previous
            if a + n == src and b + n == dst:
                previous = (a, b, n + length)
                continue
            yield previous
        previous = src, dst, length
    if previous:
        yield previous


def view(buffer, spec, count):
    dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return buffer.view(dtype[spec["bytes"]]).as_strided(
        (count, *spec["shape"]), (spec["pitch"], *spec["strides"])
    )


def replay(record, name, control, trials):
    specs = record["views"]
    (copies,) = {spec["copies"] for spec in specs}
    blocks = 2 * copies + 1
    pairs = [utils.KVCacheBlockCopy(2 * i, 2 * i + 1) for i in range(copies)]
    ids = np.asarray(pairs, dtype=np.int64).T
    original = utils._block_copy_runs

    def ordered(blocks, block_ids):
        return original(dense(blocks), block_ids)

    raw, caches, expected, inputs = [], [], [], []
    for spec in specs:
        # A guard tail exercises vLLM's view path even for an unpadded pitch.
        size = blocks * spec["pitch"] * spec["bytes"] + 64
        buf = torch.randint(256, (size,), dtype=torch.uint8, device="cuda")
        reference = buf.clone()
        oracle = view(reference, spec, blocks)
        for src, dst in pairs:
            oracle[dst].copy_(oracle[src])
        tensor = view(buf, spec, blocks)
        raw.append(buf)
        caches.append(dense(tensor) if control else tensor)
        expected.append(reference)
        inputs.append(buf.clone())

    def plan(planner):
        return np.concatenate([planner(b, ids) for b in caches], axis=1)

    old, new = plan(original), plan(ordered)
    assert list(spans(old)) == list(spans(new))
    before, after = geometry(old), geometry(new)
    assert before["bytes"] == after["bytes"]
    if control:
        assert before == after
    else:
        assert before["runs"] == sum(v["before"] for v in specs)
        assert after["runs"] == sum(v["after"] for v in specs)
        assert [after["runs"], after["tiles"]] == record["grid"]

    def run(mode):
        utils._block_copy_runs = original if mode == "original" else ordered
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        utils.copy_kv_cache_blocks_inplace(caches, blocks, pairs)
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - start) / 1e6

    try:
        modes = ["original", "ordered"]
        for mode in modes:
            for buf, source in zip(raw, inputs, strict=True):
                buf.copy_(source)
            run(mode)
            assert all(
                torch.equal(buf, target)
                for buf, target in zip(raw, expected, strict=True)
            )
            run(mode)
        rng = random.Random(2901)
        for trial in range(trials):
            rng.shuffle(modes)
            elapsed = {mode: run(mode) for mode in modes}
            print(
                json.dumps(
                    {
                        "profile": name,
                        "control": control,
                        "trial": trial,
                        "first": modes[0],
                        "original": before,
                        "ordered": after,
                        "ms": elapsed,
                        "matched": True,
                        "compared_bytes": sum(buf.numel() for buf in raw),
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )
    finally:
        utils._block_copy_runs = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()
    if version("vllm") != "0.36.0":
        raise RuntimeError("Requires vLLM 0.36.0")
    torch.manual_seed(1793)
    for path in args.records:
        for control in [False, True]:
            replay(json.loads(path.read_text()), path.parent.name, control, args.trials)


if __name__ == "__main__":
    main()
