"""Limit local reuse to a full prefill chunk for a controlled single-file test."""

from functools import wraps
from importlib.metadata import version
from inspect import signature


def ceiling(tokens, tail, original=None):
    """A cache hint can only lower the scheduler's existing upper bound."""
    if type(tokens) is not int or not 16384 <= tokens <= 67584:
        raise ValueError("Unsupported prompt size")
    if type(tail) is not int or not 0 < tail < tokens:
        raise ValueError("Expected an explicit question length")
    chunk = 4096 // 576 * 576
    end = (tokens - tail) // chunk * chunk
    return end if original is None else min(end, original)


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Only tested with vLLM 0.36.0")
    from vllm.v1.core.sched.scheduler import Scheduler

    lower = Scheduler._get_local_prefix_cache_hit
    if getattr(lower, "_rake_tail_limit", False):
        return
    if tuple(signature(lower).parameters) != (
        "self",
        "request",
        "max_cache_hit_length",
    ):
        raise RuntimeError("Unexpected cache lookup signature")

    @wraps(lower)
    def lookup(self, request, max_cache_hit_length=None):
        opts = getattr(request.sampling_params, "extra_args", None) or {}
        flag = opts.get("rake_replay_tail")
        if type(flag) is not int or flag != 1:
            return lower(self, request, max_cache_hit_length)
        if (
            self.cache_config.block_size != 576
            or self.hash_block_size != 64
            or self.max_num_scheduled_tokens != 4096
            or self.connector is not None
            or not self.mamba_shared_prefix_checkpoint
        ):
            raise RuntimeError("Replay requires the measured local BF16 geometry")
        limit = ceiling(
            request.num_prompt_tokens, opts.get("rake_suffix"), max_cache_hit_length
        )
        result = lower(self, request, limit)
        hit = result[1]
        if not 0 <= hit <= limit:
            raise RuntimeError("Observed cache hit longer than replay limit")
        print(
            "Prior chunk limit",
            request.num_prompt_tokens,
            opts["rake_suffix"],
            limit,
            hit,
            flush=True,
        )
        return result

    lookup._rake_tail_limit = True
    Scheduler._get_local_prefix_cache_hit = lookup
