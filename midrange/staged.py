"""One shared BF16 layer workspace for long, unpadded, single-file prefill."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

LIMIT = 65536
PAGE = 576


@triton.jit
def _gather(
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
):
    # Each program copies one KV head of one token. Respect the device length
    # even when the host maximum is a conservative upper bound.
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
    out = col // 256 * CAP * 1024 + row * 1024 + head * 256 + col % 256
    tl.store(dest + out, x)


@lru_cache(maxsize=1)
def workspace(device):
    return (
        torch.empty((2, LIMIT, 4, 256), device=device, dtype=torch.bfloat16),
        torch.empty(2, device=device, dtype=torch.int32),
    )


def eligible(m, query, cache):
    return (
        1024 <= m.max_query_len <= m.max_seq_len <= LIMIT
        and m.max_query_len == m.num_actual_tokens == query.shape[0]
        and m.query_start_loc.shape == (2,)
        and m.seq_lens.shape == (1,)
        and m.seq_lens.dtype == torch.int32
        and m.block_table.ndim == 2
        and m.block_table.shape[0] == 1
        and m.block_table.shape[1] * PAGE >= m.max_seq_len
        and m.block_table.stride(1) == 1
        and cache.shape[1:] == (4, PAGE, 512)
        and cache.stride(-1) == 1
        and query.device == cache.device == m.block_table.device == m.seq_lens.device
    )


def prefill(query, cache, m, output, scale):
    work, ends = workspace(query.device)
    _gather[(m.max_seq_len, 4)](
        cache, m.block_table, m.seq_lens, work, ends, *cache.stride()[:3], LIMIT, PAGE
    )
    n = m.max_seq_len
    flash_attn_varlen_func(
        q=query,
        k=work[0, :n],
        v=work[1, :n],
        out=output[: m.num_actual_tokens],
        cu_seqlens_q=m.query_start_loc,
        max_seqlen_q=m.max_query_len,
        cu_seqlens_k=ends,
        max_seqlen_k=n,
        softmax_scale=scale,
        causal=True,
        fa_version=2,
    )
    return output
