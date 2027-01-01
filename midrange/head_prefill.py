"""Prefill the four groups of Q heads with one smaller shared KV workspace."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from rake_swift.staged import LIMIT, PAGE
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func


@triton.jit
def _copy_heads(
    cache,
    table,
    used,
    dest,
    ends,
    stride_p,
    stride_h,
    stride_t,
    CAP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GROUP: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    n = tl.load(used)
    if (row == 0) & (head == 0):
        tl.store(ends, 0)
        tl.store(ends + 1, n)
    if row >= n:
        return
    col = tl.arange(0, 512)
    p = tl.load(table + row // PAGE_SIZE)
    offset = p * stride_p + head * stride_h + row % PAGE_SIZE * stride_t
    x = tl.load(cache + offset + col)
    dst = ((col // 256 * CAP + row) * GROUP + head) * 256 + col % 256
    tl.store(dest + dst, x)


@lru_cache(maxsize=2)
def workspace(device, group):
    if group not in (1, 2):
        raise ValueError("Expected one or two KV heads per step")
    return (
        torch.empty((2, LIMIT, group, 256), device=device, dtype=torch.bfloat16),
        torch.empty(2, device=device, dtype=torch.int32),
    )


def gather(cache, m, work, ends):
    _copy_heads[(m.max_seq_len, work.shape[2])](
        cache,
        m.block_table,
        m.seq_lens,
        work,
        ends,
        *cache.stride()[:3],
        LIMIT,
        PAGE,
        work.shape[2],
    )


def prefill(query, cache, m, output, scale, group=1):
    """Used after the checks in the ordinary staging path, one stream only."""
    if (
        query.shape[1:] != (16, 256)
        or output.shape[1:] != (16, 256)
        or output.shape[0] < query.shape[0]
        or query.stride(-1) != 1
        or output.stride(-1) != 1
    ):
        raise ValueError("Expected the Qwen3.5-4B query and output layout")
    work, ends = workspace(query.device, group)
    n = m.max_seq_len
    for start in range(0, 4, group):
        # One KV head serves four consecutive query heads. The four outputs
        # are disjoint, so reuse the same buffer in the same CUDA stream.
        gather(cache[:, start : start + group], m, work, ends)
        heads = slice(4 * start, 4 * (start + group))
        flash_attn_varlen_func(
            q=query[:, heads],
            k=work[0, :n],
            v=work[1, :n],
            out=output[: m.num_actual_tokens, heads],
            cu_seqlens_q=m.query_start_loc,
            max_seqlen_q=m.max_query_len,
            cu_seqlens_k=ends,
            max_seqlen_k=n,
            softmax_scale=scale,
            causal=True,
            fa_version=2,
        )
    return output
