"""Tell vLLM where an unchanged user file ends before the first request.

This is a hint for *writing* an extra cache entry. It never lengthens a
hit or substitutes token IDs. vLLM still matches all tokens on every read.
"""

from functools import wraps
from importlib.metadata import version
from inspect import signature


def choose(limit, unit, found, hint):
    if type(hint) is int and 0 < hint < limit and unit > 0:
        endpoint = hint // unit * unit
        if found < endpoint < limit:
            return endpoint
    return 0


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Only tested with vLLM 0.36.0")
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._get_local_prefix_cache_hit
    if getattr(original, "_rake_junction", False):
        return
    if list(signature(original).parameters) != [
        "self",
        "request",
        "max_cache_hit_length",
    ]:
        raise RuntimeError("Unknown scheduler signature")

    @wraps(original)
    def lookup(self, request, max_cache_hit_length=None):
        result = original(self, request, max_cache_hit_length)
        if not self.mamba_shared_prefix_checkpoint or self.connector is not None:
            return result
        blocks, found, boundary, diverged = result
        args = getattr(request.sampling_params, "extra_args", None) or {}
        suffix = args.get("rake_suffix")
        if type(suffix) is not int or not 0 < suffix < request.num_prompt_tokens:
            return result
        hint = request.num_prompt_tokens - suffix
        tip = (
            (request.num_prompt_tokens - 1)
            // self.hash_block_size
            * self.hash_block_size
        )
        if tip <= hint:
            return result
        pos = choose(
            request.num_prompt_tokens,
            self.block_size,
            found,
            hint,
        )
        if pos and not boundary and not diverged and not request.num_computed_tokens:
            return blocks, found, pos, diverged
        return result

    lookup._rake_junction = True
    Scheduler._get_local_prefix_cache_hit = lookup
