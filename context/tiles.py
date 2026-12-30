"""Tune vLLM's Triton split-KV launch for short, grouped verification queries.

Use a private copy of the Python dispatcher and unchanged upstream kernels.
No process-wide kernel, launcher or module mutation. Requires vLLM 0.36.0.
"""

from types import FunctionType


class Launch:
    def __init__(self, launch, rows, tile, warps, stages, *, reduction):
        self.launch = launch
        self.rows = rows
        self.tile = tile
        self.warps = warps
        self.stages = stages
        self.reduction = reduction

    def __getitem__(self, grid):
        def invoke(**kwargs):
            if len(grid) != 3 and not self.reduction:
                return self.launch[grid](**kwargs)
            if kwargs["HEAD_SIZE"] != 256 or kwargs["num_query_heads"] != 16:
                raise RuntimeError("Expected Qwen3.5-4B attention")
            block_q = self.rows // 4
            kwargs.update(BLOCK_Q=block_q, TILE_SIZE=self.tile)
            if self.reduction:
                return self.launch[grid](**kwargs)
            if kwargs["num_queries_per_kv"] != 4 or kwargs["BLOCK_SIZE"] % self.tile:
                raise RuntimeError("Unknown KV layout")
            blocks = kwargs["query_ptr"].shape[0] // block_q + kwargs["num_seqs"]
            kwargs.update(
                BLOCK_M=self.rows, num_warps=self.warps, num_stages=self.stages
            )
            return self.launch[(blocks, *grid[1:])](**kwargs)

        return invoke


def private(function, **overrides):
    result = FunctionType(
        function.__code__,
        {**function.__globals__, **overrides},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def configure(rows, tile, warps, stages):
    from vllm.v1.attention.ops import triton_unified_attention as attention

    def wrap(fn, reduction):
        return Launch(fn, rows, tile, warps, stages, reduction=reduction)

    return private(
        attention.unified_attention,
        kernel_unified_attention=wrap(attention.kernel_unified_attention, False),
        reduce_segments=wrap(attention.reduce_segments, True),
    )
