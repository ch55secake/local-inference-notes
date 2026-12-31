"""Make an already computed, in-page file checkpoint reachable in both caches."""

from functools import wraps
from importlib.metadata import version
from inspect import signature


def unit(scheduler, request, args):
    """Use the 64-token match unit only for a supported, local file request."""
    if (
        scheduler.mamba_partial_cache_hit
        and scheduler.block_size == 576
        and scheduler.hash_block_size == 64
        and 16384 <= request.num_prompt_tokens <= 67584
        and args.get("rake_boundary", "both") in ("state", "both")
    ):
        return 64
    return scheduler.block_size


def index_tail(pool, request, attention, recurrent, raw_hash):
    """Give a completed attention page a second key for a shorter exact prefix.

    Require an actual recurrent state at the same position and a primary
    attention key matching this request through a *later* boundary in the
    same page. Normal vLLM lookup, copy-on-write and eviction remain intact.
    """
    args = getattr(request.sampling_params, "extra_args", None) or {}
    suffix = args.get("rake_suffix")
    n = request.num_prompt_tokens
    pos = request.shared_prefix_boundary
    if not (
        type(suffix) is int
        and 0 < suffix < n
        and args.get("rake_boundary", "both") == "both"
        and 16384 <= n <= 67584
        and pool.hash_block_size == 64
        and attention.block_size == 576
        and pos == (n - suffix) // 64 * 64
        and 0 < pos < n <= request.num_computed_tokens
        and pos % 576
        and len(request.block_hashes) >= pos // 64
    ):
        return False
    blocks = attention.req_to_blocks.get(request.request_id)
    idx = pos // 576
    if not blocks or idx >= len(blocks):
        return False
    b = blocks[idx]
    end = b.block_hash_num_tokens
    if (
        b.is_null
        or b.ref_cnt < 1
        or pool.is_block_unmaterialized(b)
        or b.block_hash is None
        or not end
        or end % 64
        or not pos < end <= min((idx + 1) * 576, request.num_computed_tokens)
        or len(request.block_hashes) < end // 64
        or raw_hash(b.block_hash) != request.block_hashes[end // 64 - 1]
    ):
        return False
    key = request.block_hashes[pos // 64 - 1]
    gid = attention.kv_cache_group_id
    if pool.get_cached_block(key, [gid]):
        return False
    states = pool.get_cached_block(key, recurrent)
    if not states or any(
        state.is_null
        or state.block_hash_num_tokens != pos
        or pool.is_block_unmaterialized(state)
        for state in states
    ):
        return False
    old = b.block_hash, end, b.ref_cnt
    stored = pool.cache_partial_block(
        request=request,
        block=b,
        num_tokens=pos,
        kv_cache_group_id=gid,
        block_size=attention.block_size,
    )
    if (
        old != (b.block_hash, b.block_hash_num_tokens, b.ref_cnt)
        or pool.is_block_unmaterialized(b)
        or stored is None
    ):
        raise RuntimeError("Indexing the file boundary changed the source page")
    return True


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("File-end indexing needs vLLM 0.36.0")
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_block_hash
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.request import RequestStatus

    finish = KVCacheManager.free
    if getattr(finish, "_rake_file_end", False):
        return
    if tuple(signature(finish).parameters) != ("self", "request"):
        raise RuntimeError("Unexpected cache manager")

    @wraps(finish)
    def done(self, request):
        if (
            self.mamba_shared_prefix_checkpoint
            and request.shared_prefix_boundary
            and request.status
            in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
        ):
            managers = self.coordinator.single_type_managers
            kv = [m for m in managers if type(m) is FullAttentionManager]
            states = [
                m.kv_cache_group_id for m in managers if isinstance(m, MambaManager)
            ]
            if (
                len(managers) == 4
                and len(kv) == 1
                and len(states) == 3
                and all(m.block_size == 576 for m in managers)
                and index_tail(self.block_pool, request, kv[0], states, get_block_hash)
                and not getattr(done, "_rake_seen", False)
            ):
                print(
                    "Indexed in-page file checkpoint",
                    request.shared_prefix_boundary,
                    flush=True,
                )
                done._rake_seen = True
        return finish(self, request)

    done._rake_file_end = True
    KVCacheManager.free = done
