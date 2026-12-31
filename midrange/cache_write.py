"""Validate vLLM INT8 writes and whole-page copies for two physical layouts."""

import json

import torch
from cache_layout import HEAD_BYTES, PAGE, unpack
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_per_token_head_quant as write,
)
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import KVQuantMode
from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace


@torch.inference_mode()
def check(order, pad):
    pages = 5
    count = pages * PAGE
    raw = torch.zeros((pages, 4 * HEAD_BYTES + pad), device="cuda", dtype=torch.int8)
    shape = (pages, 4, PAGE, 520)
    store = raw[:, : 4 * HEAD_BYTES]
    if order == "HND":
        data = store.view(shape)
    else:
        data = store.view(pages, PAGE, 4, 520).transpose(1, 2)
    inline = unpack(torch.zeros_like(data), split=False)
    planes = unpack(data)
    for n in (1, 9, 1187, 4032):
        source = torch.randn((n, 2, 4, 256), device="cuda", dtype=torch.bfloat16)
        source[0, 0, 0].zero_()
        slots = torch.randperm(count, device="cuda")[:n]
        if n > 1:
            slots[2::11] = -1
        for dest in (inline, planes):
            write(
                source[:, 0],
                source[:, 1],
                *dest,
                slots,
                KVQuantMode.INT8_PER_TOKEN_HEAD,
            )
        for normal, shifted in zip(inline, planes, strict=True):
            if normal.ndim == 4:
                normal = normal[..., :256]
            if not torch.equal(normal, shifted):
                raise ValueError((order, pad, n, "write"))
        if torch.count_nonzero(raw[:, 4 * HEAD_BYTES :]):
            raise ValueError((order, pad, n, "padding"))
    copy_kv_cache_blocks_inplace([data], pages, [KVCacheBlockCopy(3, 1)])
    for normal, shifted in zip(inline, planes, strict=True):
        original = normal[3, ..., :256] if normal.ndim == 4 else normal[3]
        if not torch.equal(original, shifted[1]):
            raise ValueError((order, pad, "copy"))
    if torch.count_nonzero(raw[:, 4 * HEAD_BYTES :]):
        raise ValueError((order, pad, "copy padding"))
    print(
        json.dumps({"order": order, "padding": pad, "writes": 4, "copy": True}),
        flush=True,
    )


if __name__ == "__main__":
    torch.manual_seed(381)
    for layout in ("HND", "NHD"):
        for extra in (0, 16384):
            check(layout, extra)
