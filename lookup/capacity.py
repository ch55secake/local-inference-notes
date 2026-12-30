"""Estimate the vLLM hybrid cache for just this Qwen3.5-4B configuration.

Use FP32 for the recurrent state and two-byte conv and attention elements.
There are 24 recurrent and 8 attention layers. With prefix reuse disabled
vLLM reserves 1 + k blocks in each Mamba group. An extra block is null.
"""

import json
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIB = 1024**2


def estimate(k, context=1600):
    # 32 value heads with 128 x 128 states, one convolution over Q, K, V.
    recurrent = 32 * 128 * 128 * 4
    convolution = (4 - 1 + k) * (16 + 16 + 32) * 128 * 2
    # K and V, four heads, 256 elements each. Aligned in multiples of 64.
    kv_per_token = 2 * 4 * 256 * 2
    block_size = 64 * ceil((recurrent + convolution) / (64 * kv_per_token))
    block_bytes = 8 * block_size * kv_per_token
    blocks = 3 * (1 + k) + ceil(context / block_size)
    assert block_bytes % MIB == 0
    return block_size, blocks, block_bytes // MIB


def main():
    meta = json.loads((HERE / "original/experiment.json").read_text())
    assert meta["max_width"] == 15 and meta["kv_mib"] == 1080
    device = meta["footprint_after_prime"]["device_mib"]
    budget = device * meta["allocator_fraction"]
    previous_peak = 4578  # Final peak reserved, including the 1080 MiB pool
    log = (HERE / "wide-initial.txt").read_text()
    tokens, blocks, size = estimate(31)
    assert f"block size to {tokens} tokens" in log
    assert f"{blocks * size / 1024:.2f} GiB KV cache is needed" in log
    assert f"({(1408 // size - 1) * size / 1024:.2f} GiB)" in log
    feasible = []
    for k in range(15, 32):
        tokens, blocks, size = estimate(k)
        need = (blocks + 1) * size
        # Include one more page than the null block and the minimum live pages.
        pool = need + size
        headroom = budget - (previous_peak - meta["kv_mib"] + pool)
        if headroom >= 128:
            feasible.append((k, pool))
        if k in {15, 19, 20, 23, 31}:
            print(k, "proposals,", tokens, "tokens/page,", need, "MiB minimum")
    assert max(feasible) == (19, 1300)


if __name__ == "__main__":
    main()
