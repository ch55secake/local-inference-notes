"""Test refreshing the file checkpoint on a hit that continues into a question.

This changes eviction priority only. The scheduler still computes the hit,
matches its own keys and copies writable state using its normal rules.
"""

from functools import wraps
from importlib.metadata import version
from inspect import signature

UNIT = 64
PAGE = 576


def boundary(request):
    args = getattr(request.sampling_params, "extra_args", None) or {}
    switch = args.get("rake_keep_file")
    suffix = args.get("rake_suffix")
    size = request.num_prompt_tokens
    if (
        type(switch) is not int
        or switch not in (0, 1)
        or type(suffix) is not int
        or not 0 < suffix < size
        or not 16384 <= size <= 67584
    ):
        return None
    point = (size - suffix) // UNIT * UNIT
    if point < 16384 or len(request.block_hashes) < point // UNIT:
        return None
    return switch, point


def assess(pool, request, groups, point, hit, enabled, promote):
    """Inspect the same keys on both arms. Refresh only a confirmed match."""
    hashes = request.block_hashes
    attention, states = groups
    key = hashes[point // UNIT - 1]
    path = [(key, attention), (key, states)]

    def present(h, ids):
        blocks = pool.get_cached_block(h, ids)
        return bool(blocks) and all(
            not b.is_null and not pool.is_block_unmaterialized(b) for b in blocks
        )

    mask = sum(1 << i for i, (k, g) in enumerate(path) if present(k, g))
    # Count earlier attention pages to help distinguish eviction of a single
    # recurrent entry from a missing page at the beginning of the file.
    pages = (point - 1) // PAGE
    intact = sum(
        present(hashes[i * (PAGE // UNIT) - 1], attention) for i in range(1, pages + 1)
    )
    moved = 0
    if enabled and mask == 3 and hit >= point and intact == pages:
        moved = promote(pool, path)
    return mask, pages, intact, moved


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("File checkpoint experiment needs vLLM 0.36.0")
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )

    from .recent import promote

    compute = KVCacheManager.get_computed_blocks
    if getattr(compute, "_rake_file_use", False):
        return
    if tuple(signature(compute).parameters) != (
        "self",
        "request",
        "max_cache_hit_length",
    ):
        raise RuntimeError("Unexpected prefix cache interface")

    @wraps(compute)
    def lookup(self, request, max_cache_hit_length=None):
        result = compute(self, request, max_cache_hit_length)
        info = boundary(request)
        if info is None or not self.mamba_shared_prefix_checkpoint:
            return result
        managers = self.coordinator.single_type_managers
        att = [m.kv_cache_group_id for m in managers if type(m) is FullAttentionManager]
        rec = [m.kv_cache_group_id for m in managers if isinstance(m, MambaManager)]
        if (
            len(att) != 1
            or len(rec) != 3
            or len(managers) != 4
            or any(m.block_size != PAGE for m in managers)
            or self.block_pool.hash_block_size != UNIT
        ):
            raise RuntimeError("File checkpoint experiment requires the BF16 worker")
        switch, point = info
        hit = result[1]
        measurements = assess(
            self.block_pool, request, (att, rec), point, hit, switch, promote
        )
        print(
            "File checkpoint audit",
            switch,
            request.num_prompt_tokens,
            point,
            hit,
            *measurements,
            flush=True,
        )
        return result

    lookup._rake_file_use = True
    KVCacheManager.get_computed_blocks = lookup
