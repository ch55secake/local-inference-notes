"""Spread existing recurrent checkpoints evenly across a prefill.

A dense vLLM 0.36.0 intermediate chunk stores a state at its end and may
export a second state inside it. Move only this optional internal state.
The prompt boundary and token matching logic remain vLLM's.
"""

from functools import wraps
from importlib.metadata import version
from inspect import signature

CONSERVATIVE = False


def interior(start, end, block):
    if block <= 0 or start % block or end % block or end - start < 2 * block:
        return 0
    return start + ((end - start) // (2 * block)) * block


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Checkpoint selection needs vLLM 0.36.0")
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import (
        get_reusable_prefix_length,
        is_mamba_prefill_checkpoint_valid,
    )

    original = MambaManager._select_prefill_checkpoint
    if getattr(original, "_rake_midpoint", False):
        return
    if tuple(signature(original).parameters) != (
        "self",
        "query_start",
        "query_end",
        "prefill_end",
        "num_prompt_tokens",
        "retention_interval",
    ):
        raise RuntimeError("Unexpected Mamba prefill checkpoint API")

    @wraps(original)
    def choose(
        self, query_start, query_end, prefill_end, num_prompt_tokens, retention_interval
    ):
        chosen = original(
            self,
            query_start,
            query_end,
            prefill_end,
            num_prompt_tokens,
            retention_interval,
        )
        if (
            not chosen
            or retention_interval is not None
            or num_prompt_tokens is None
            or query_end >= num_prompt_tokens
            or (CONSERVATIVE and query_end >= num_prompt_tokens - self.block_size)
            or chosen
            == get_reusable_prefix_length(
                num_prompt_tokens,
                self.block_pool.num_hash_lookahead_tokens,
                self.cache_hit_alignment_tokens,
            )
        ):
            return chosen
        point = interior(query_start, query_end, self.block_size)
        if point and is_mamba_prefill_checkpoint_valid(
            query_start,
            query_end,
            point,
            self.block_pool.hash_block_size,
            self.prefill_checkpoint_alignment,
        ):
            if point != chosen and not getattr(choose, "_reported", False):
                choose._reported = True
                print(
                    "Interior prefill checkpoint",
                    chosen - query_start,
                    "to",
                    point - query_start,
                    "of",
                    query_end - query_start,
                    flush=True,
                )
            return point
        return chosen

    choose._rake_midpoint = True
    MambaManager._select_prefill_checkpoint = choose
