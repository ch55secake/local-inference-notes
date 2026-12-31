"""Expand one Marlin W4 matrix into temporary BF16 storage on the GPU."""

import torch
import triton
import triton.language as tl


@triton.jit
def _expand(words, scales, output, N: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)[:, None]
    col = tl.program_id(1) * W + tl.arange(0, W)[None, :]
    # Marlin arranges a 16 by 64 tile as 32 groups, each with four words.
    group = (col % 8) * 4 + (row % 8) // 2
    pos = (row // 16) * (2 * N) + (col // 64) * 128 + 4 * group + col // 16 % 4
    shift = 4 * ((row % 2) * 4 + (col // 8 % 2) * 2 + row // 8 % 2)
    packed = tl.load(words + pos)
    value = ((packed >> shift) & 15) - 8
    scale_col = col // 64 * 64 + col % 8 * 8 + (col // 8 % 8)
    scale = tl.load(scales + (row // 32) * N + scale_col)
    tl.store(output + row * N + col, value.to(tl.float32) * scale.to(tl.float32))


def expand(words, scales, out):
    k, n = out.shape
    if (
        k % 32
        or n % 128
        or words.shape != (k // 16, n * 2)
        or words.dtype != torch.int32
        or scales.shape != (k // 32, n)
        or scales.dtype != torch.bfloat16
        or out.dtype != scales.dtype
        or not all(
            t.is_contiguous() and t.device == out.device for t in (words, scales, out)
        )
        or not out.is_cuda
    ):
        raise ValueError(
            "Expected contiguous Marlin symmetric W4g32 on one CUDA device"
        )
    _expand[(k // 16, n // 128)](words, scales, out, n, 128, num_warps=4)
    return out
