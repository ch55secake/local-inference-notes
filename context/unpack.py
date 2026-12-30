"""Gather one sequence's cached INT8 keys and values for FlashAttention prefill."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

LIMIT = 262144
PAGE = 1152
N_PAGES = (LIMIT + PAGE - 1) // PAGE


@triton.jit
def _expand(
    raw,
    scale,
    pages,
    used,
    dest,
    raw_page,
    raw_step,
    raw_head,
    scale_page,
    scale_step,
    scale_head,
    PAGE_SIZE: tl.constexpr,
    STEP: tl.constexpr,
):
    # One program reads a small run of slots in one page of one KV head.
    pos = tl.program_id(0) * STEP
    n = tl.load(used)
    if pos >= n:
        return
    page = tl.load(pages + pos // PAGE_SIZE)
    head = tl.program_id(1)
    t = tl.arange(0, STEP)
    d = tl.arange(0, 256)
    slot = pos % PAGE_SIZE + t
    offset = page * raw_page + slot * raw_step + head * raw_head
    s = tl.load(
        scale + page * scale_page + slot * scale_step + head * scale_head,
        mask=pos + t < n,
        other=0.0,
    )
    x = tl.load(raw + offset[:, None] + d[None, :], mask=pos + t[:, None] < n, other=0)
    y = (x.to(tl.float32) * s[:, None]).to(tl.bfloat16)
    dest_idx = ((pos + t) * 4 + head) * 256
    tl.store(dest + dest_idx[:, None] + d[None, :], y, mask=pos + t[:, None] < n)


@lru_cache(maxsize=1)
def workspace(device):
    # The launcher serves one GPU. All attention layers reuse this space.
    data = torch.empty((2, N_PAGES, PAGE, 4, 256), device=device, dtype=torch.bfloat16)
    index = torch.arange(N_PAGES, device=device, dtype=torch.int32).view(1, -1)
    return data, index


def expand(raw, scales, table, lengths, maximum, out):
    if not (
        raw.dtype == torch.int8
        and raw.stride(-1) == 1
        and raw.shape[1:] == (PAGE, 4, 260)
        and scales.dtype == torch.float32
        and scales.shape == raw.shape[:3]
        and table.ndim == 2
        and table.shape[0] == 1
        and table.stride(-1) == 1
        and table.shape[1] * PAGE >= maximum
        and lengths.shape == (1,)
        and out.is_contiguous()
        and out.dtype == torch.bfloat16
        and out.shape[1:] == (PAGE, 4, 256)
        and out.shape[0] * PAGE >= maximum
    ):
        raise ValueError("Unexpected INT8 prefill cache layout")
    step = 16
    _expand[(triton.cdiv(maximum, step), 4)](
        raw,
        scales,
        table,
        lengths,
        out,
        *raw.stride()[:3],
        *scales.stride(),
        PAGE_SIZE=PAGE,
        STEP=step,
        num_warps=4,
    )
