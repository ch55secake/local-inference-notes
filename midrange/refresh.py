"""Keep earlier recurrent states of recently read documents in the GPU LRU.

A Mamba prefix hit normally touches only the last state. Refresh the eviction
priority of *existing* block-aligned predecessors, without pinning them. Never
synthesize a cache key, alter a match or substitute any state.
"""

from functools import wraps
from importlib.metadata import version
from inspect import signature

# Preserve the natural recency order on fine-grained tail hits.
ALIGNED_ONLY = True


def eligible(n, block_size, hash_unit):
    return (
        block_size == 576
        and hash_unit == 64
        and n > block_size
        and (not ALIGNED_ONLY or n % block_size == 0)
    )


def refresh(pool, hashes, groups, stop):
    # Query the pool with vLLM's own complete prefix hashes and group IDs.
    # Skip entries belonging to a running request or an unfinished kernel.
    found = []
    seen = set()
    for index in range(min(len(hashes), stop)):
        matches = pool.get_cached_block(hashes[index], groups)
        if not matches or any(
            b.is_null or b.ref_cnt or pool.is_block_unmaterialized(b) for b in matches
        ):
            continue
        for b in matches:
            if b.block_id not in seen:
                found.append(b)
                seen.add(b.block_id)
    if found:
        free = pool.get_num_free_blocks()
        pool.touch(found)
        pool.free_blocks(found)
        if free != pool.get_num_free_blocks() or any(b.ref_cnt for b in found):
            raise RuntimeError("Cache reference count changed during refresh")
    return len(found)


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Prefix refresh needs vLLM 0.36.0")
    from vllm.v1.core.kv_cache_utils import resolve_block_hashes
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    original = MambaManager.find_longest_cache_hit.__func__
    if getattr(original, "_rake_refresh", False):
        return
    if tuple(signature(original).parameters) != (
        "cls",
        "block_hashes",
        "max_length",
        "kv_cache_group_ids",
        "block_pool",
        "block_size",
        "manager_config",
        "alignment_tokens",
        "dcp_world_size",
        "num_request_tokens",
    ):
        raise RuntimeError("Unknown Mamba cache lookup")

    @wraps(original)
    def lookup(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        block_size,
        manager_config,
        alignment_tokens,
        dcp_world_size=1,
        num_request_tokens=None,
    ):
        result = original(
            cls,
            block_hashes,
            max_length,
            kv_cache_group_ids,
            block_pool,
            block_size,
            manager_config,
            alignment_tokens,
            dcp_world_size,
            num_request_tokens,
        )
        _, n = result
        if eligible(n, block_size, block_pool.hash_block_size):
            hashes = resolve_block_hashes(
                block_hashes, block_pool.hash_block_size, block_size
            )
            refreshed = refresh(
                block_pool, hashes, kv_cache_group_ids, (n - 1) // block_size
            )
            if refreshed and not getattr(lookup, "_reported", False):
                lookup._reported = True
                print("Refreshed earlier recurrent checkpoints", refreshed, flush=True)
        return result

    lookup._rake_refresh = True
    MambaManager.find_longest_cache_hit = classmethod(lookup)
