"""Keep a path back to the last large request during a new prefill.

Remember only existing vLLM keys. Do not pin, store tensors, extend hits or
replace matching. Promote only a complete path, at most once per chunk. One
request at a time, BF16 Qwen3.5-4B with 576-token pages and 64-token hashes.
"""

from functools import wraps
from importlib.metadata import version
from inspect import signature

PAGE = 576
UNIT = 64
STRIDE = PAGE // UNIT


def remember(pool, request, attention, recurrent):
    """Record full attention pages and up to two existing tail checkpoints."""
    size = request.num_prompt_tokens
    if pool.hash_block_size != UNIT or not 16384 <= size <= 67584:
        return None
    hashes = request.block_hashes
    end = min(len(hashes), (size - 1) // UNIT)
    boundaries = []
    for index in range(end - 1, max(-1, end - 1 - 2 * STRIDE), -1):
        key = hashes[index]
        if pool.get_cached_block(key, recurrent) and pool.get_cached_block(
            key, attention
        ):
            boundaries.append(index)
            if len(boundaries) == 2:
                break
    if not boundaries:
        return None
    # Hash indices start at zero. Keep the partial last page at each junction.
    pages = set(range(STRIDE - 1, boundaries[0], STRIDE))
    pages.update(boundaries)
    return (
        recurrent[0],
        [(hashes[index], attention) for index in sorted(pages)]
        + [(hashes[index], recurrent) for index in boundaries],
    )


def promote(pool, path):
    """Refresh the existing LRU entries only while the path is still intact."""
    seen, ready = set(), []
    for key, group in path:
        matched = pool.get_cached_block(key, group)
        if not matched:
            return 0
        for b in matched:
            if b.is_null or pool.is_block_unmaterialized(b):
                return 0
            if b.ref_cnt or b.block_id in seen:
                continue
            if b.prev_free_block is None:
                return 0
            ready.append(b)
            seen.add(b.block_id)
    if ready:
        count = pool.get_num_free_blocks()
        pool.touch(ready)
        pool.free_blocks(ready)
        if count != pool.get_num_free_blocks() or any(b.ref_cnt for b in ready):
            raise RuntimeError("Refreshing the previous file changed free blocks")
    return len(ready)


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Previous-file policy needs vLLM 0.36.0")
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )

    finish = KVCacheManager.free
    prepare = MambaManager.prepare_prefill_checkpoint
    if getattr(finish, "_rake_recent", False):
        return
    if tuple(signature(finish).parameters) != ("self", "request") or tuple(
        signature(prepare).parameters
    ) != (
        "self",
        "request",
        "total_computed_tokens",
        "num_tokens_main_model",
        "prefill_end",
        "num_prompt_tokens",
        "retention_interval",
    ):
        raise RuntimeError("Unexpected vLLM cache API")

    @wraps(finish)
    def done(self, request):
        result = finish(self, request)
        pool = self.block_pool
        pool._rake_previous = None
        if not self.mamba_shared_prefix_checkpoint:
            return result
        managers = self.coordinator.single_type_managers
        if any(m.block_size != PAGE for m in managers):
            return result
        attention = [
            m.kv_cache_group_id for m in managers if isinstance(m, FullAttentionManager)
        ]
        recurrent = [
            m.kv_cache_group_id for m in managers if isinstance(m, MambaManager)
        ]
        if len(attention) == 1 and len(recurrent) == 3 and len(managers) == 4:
            pool._rake_previous = remember(pool, request, attention, recurrent)
        return result

    @wraps(prepare)
    def start(
        self,
        request,
        total_computed_tokens,
        num_tokens_main_model,
        prefill_end=0,
        num_prompt_tokens=None,
        retention_interval=None,
    ):
        pool = self.block_pool
        path = getattr(pool, "_rake_previous", None)
        if (
            path
            and request is not None
            and retention_interval is None
            and path[0] == self.kv_cache_group_id
            and 16384 <= request.num_prompt_tokens <= 67584
            and request.num_prompt_tokens - total_computed_tokens >= 1024
        ):
            count = promote(pool, path[1])
            if count and not getattr(self, "_rake_seen", False):
                self._rake_seen = True
                print("Promoted previous file blocks", count, flush=True)
        return prepare(
            self,
            request,
            total_computed_tokens,
            num_tokens_main_model,
            prefill_end,
            num_prompt_tokens,
            retention_interval,
        )

    done._rake_recent = True
    KVCacheManager.free = done
    MambaManager.prepare_prefill_checkpoint = start
