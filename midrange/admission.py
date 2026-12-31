"""Prefer a complete file over unused interior states when cache space runs out.

On a cold, chunked prefill, put finished recurrent snapshots from earlier
chunks in vLLM's lower eviction tier. The final chunk and its file junction
stay in the ordinary LRU. A later hit can promote an interior state normally.
No block remains pinned, no new cache entries are created and matching is
unchanged. This policy targets one active request on vLLM 0.36.0.
"""

from functools import wraps
from importlib.metadata import version
from inspect import signature


def lower_priority(pool, group, hashes, block, position, length, visited):
    """Only consider complete, free block-aligned states of this prompt."""
    if block != 576 or pool.hash_block_size != 64:
        return 0
    stride = block // pool.hash_block_size
    stop = min(position // block, length // block - 2, len(hashes) // stride)
    ready = []
    for i in range(stop):
        if i in visited:
            continue
        matches = pool.get_cached_block(hashes[(i + 1) * stride - 1], [group])
        if not matches:
            continue
        (b,) = matches
        if (
            b.is_null
            or b.ref_cnt
            or b.prev_free_block is None
            or pool.is_block_unmaterialized(b)
            or b.block_hash_num_tokens != (i + 1) * block
        ):
            continue
        ready.append(b)
        visited.add(i)
    if ready:
        free = pool.get_num_free_blocks()
        pool.deprioritize_blocks(ready)
        if free != pool.get_num_free_blocks() or any(b.ref_cnt for b in ready):
            raise RuntimeError("Admission changed the number of free cache entries")
    return len(ready)


def track(manager, request, start):
    if request is None or request.num_prompt_tokens < 16384:
        return
    if start == 0:
        manager._rake_admission = (request.request_id, set())
        return
    if start >= request.num_prompt_tokens:
        return
    previous = getattr(manager, "_rake_admission", None)
    if previous is None or previous[0] != request.request_id:
        return
    n = lower_priority(
        manager.block_pool,
        manager.kv_cache_group_id,
        request.block_hashes,
        manager.block_size,
        start,
        request.num_prompt_tokens,
        previous[1],
    )
    if n and not getattr(manager, "_rake_reported", False):
        manager._rake_reported = True
        print("Admitted intermediate states at lower priority", n, flush=True)


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Checkpoint admission needs vLLM 0.36.0")
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    original = MambaManager.prepare_prefill_checkpoint
    if getattr(original, "_rake_admission", False):
        return
    if tuple(signature(original).parameters) != (
        "self",
        "request",
        "total_computed_tokens",
        "num_tokens_main_model",
        "prefill_end",
        "num_prompt_tokens",
        "retention_interval",
    ):
        raise RuntimeError("Unexpected recurrent checkpoint API")

    @wraps(original)
    def prepare(
        self,
        request,
        total_computed_tokens,
        num_tokens_main_model,
        prefill_end=0,
        num_prompt_tokens=None,
        retention_interval=None,
    ):
        if retention_interval is None and self.prefix_caching:
            track(self, request, total_computed_tokens)
        return original(
            self,
            request,
            total_computed_tokens,
            num_tokens_main_model,
            prefill_end,
            num_prompt_tokens,
            retention_interval,
        )

    prepare._rake_admission = True
    MambaManager.prepare_prefill_checkpoint = prepare
