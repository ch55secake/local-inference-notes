"""Give two complete paths to attached files another turn in the free queue.

vLLM owns every block, prefix lookup and copy. This experiment stores only
existing lookup keys and group numbers. An inactive block stays evictable.
"""

from dataclasses import dataclass
from functools import wraps
from importlib.metadata import version
from inspect import signature

UNIT = 64
PAGE = 576
STRIDE = PAGE // UNIT


@dataclass(frozen=True)
class Entry:
    identity: object
    point: int
    path: tuple


def wanted(request):
    if request is None or not 16384 <= request.num_prompt_tokens <= 68608:
        return False
    args = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
    flag = args.get("rake_keep_file")
    return type(flag) is int and flag == 1


def existing(pool, hashes, point, attention, recurrent):
    """Look just before the first question, never inside its continuation."""
    if (
        point < PAGE
        or point % UNIT
        or point > len(hashes) * UNIT
        or pool.hash_block_size != UNIT
    ):
        return None
    end = point // UNIT
    for n in range(end, max(0, end - 2 * STRIDE), -1):
        key = hashes[n - 1]
        if not (
            pool.get_cached_block(key, recurrent)
            and pool.get_cached_block(key, attention)
        ):
            continue
        full = [(hashes[i - 1], attention) for i in range(STRIDE, n, STRIDE)]
        path = (*full, (key, attention), (key, recurrent))
        return Entry(hashes[STRIDE - 1], n * UNIT, path)
    return None


def finish(pool, new, promote):
    """Use at most two files. Drop a stale path rather than restoring it."""
    former = getattr(pool, "_rake_attachments", ())
    pairs = [r for r in former if new is None or new.identity != r.identity]
    if new:
        pairs.append(new)
    kept = []
    moved = 0
    for r in pairs[-2:]:
        # promote checks all pages before changing any free-list position.
        n = promote(pool, r.path)
        if n:
            kept.append(r)
            moved += n
    pool._rake_attachments = tuple(kept)
    return len(kept), moved


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("This experiment requires vLLM 0.36.0")
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.request import RequestStatus

    from .protect_file import boundary
    from .recent import promote

    release = KVCacheManager.free
    prepare = MambaManager.prepare_prefill_checkpoint
    if getattr(release, "_rake_active_files", False):
        return
    if tuple(signature(release).parameters) != ("self", "request") or tuple(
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
        raise RuntimeError("Unexpected cache manager signatures")

    @wraps(release)
    def done(self, request):
        result = release(self, request)
        if not (
            self.mamba_shared_prefix_checkpoint
            and wanted(request)
            and request.status
            in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
        ):
            return result
        managers = self.coordinator.single_type_managers
        attention = [
            m.kv_cache_group_id for m in managers if type(m) is FullAttentionManager
        ]
        recurrent = [
            m.kv_cache_group_id for m in managers if isinstance(m, MambaManager)
        ]
        pool = self.block_pool
        if not (
            len(managers) == 4
            and len(attention) == 1
            and len(recurrent) == 3
            and all(m.block_size == PAGE for m in managers)
            and pool.hash_block_size == UNIT
        ):
            raise RuntimeError("Unexpected cache layout for active files")
        mark = boundary(request)
        new = (
            existing(pool, request.block_hashes, mark[1], attention, recurrent)
            if mark
            else None
        )
        count, moved = finish(pool, new, promote)
        print(
            "Active file paths",
            request.num_prompt_tokens,
            mark[1] if mark else 0,
            new.point if new else 0,
            count,
            moved,
            flush=True,
        )
        return result

    @wraps(prepare)
    def advance(
        self,
        request,
        total_computed_tokens,
        num_tokens_main_model,
        prefill_end=0,
        num_prompt_tokens=None,
        retention_interval=None,
    ):
        paths = getattr(self.block_pool, "_rake_attachments", ())
        if (
            paths
            and request is not None
            and retention_interval is None
            and request.num_prompt_tokens - total_computed_tokens >= 1024
            and self.kv_cache_group_id == paths[0].path[-1][1][0]
            and wanted(request)
        ):
            for entry in paths:
                promote(self.block_pool, entry.path)
        return prepare(
            self,
            request,
            total_computed_tokens,
            num_tokens_main_model,
            prefill_end,
            num_prompt_tokens,
            retention_interval,
        )

    done._rake_active_files = True
    KVCacheManager.free = done
    MambaManager.prepare_prefill_checkpoint = advance
