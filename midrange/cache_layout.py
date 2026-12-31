"""Partition one vLLM INT8 page into aligned planes, keeping its byte count."""

import torch

PAGE = 1152
HEAD_BYTES = PAGE * 520


def unpack(storage, split=True):
    """Return K, V, K scales and V scales with token-major logical views."""
    if (
        storage.ndim != 4
        or storage.shape[1:] != (4, PAGE, 520)
        or storage.dtype != torch.int8
        or storage.stride()[1:] not in ((HEAD_BYTES, 520, 1), (520, 4 * 520, 1))
        or storage.stride(0) < 4 * HEAD_BYTES
        or storage.stride(0) % 16
        or storage.storage_offset() % 16
    ):
        raise ValueError("Unexpected storage for Qwen per-token INT8 cache")
    if not split:
        k, v = storage.transpose(1, 2).split(260, dim=-1)
        return k, v, *(x[..., 256:].view(torch.float32)[..., 0] for x in (k, v))

    # The scheduler may pad a page or allocate in NHD order. Use its exact
    # physical page stride and keep all four planes entirely inside one head.
    shape = (storage.shape[0], 4, PAGE)
    groups = storage.as_strided(
        (*shape[:2], HEAD_BYTES), (storage.stride(0), HEAD_BYTES, 1)
    )
    keys, values, ks, vs = groups.split(
        [PAGE * 256, PAGE * 256, PAGE * 4, PAGE * 4], dim=2
    )
    return tuple(x.view(*shape, 256).transpose(1, 2) for x in (keys, values)) + tuple(
        x.view(torch.float32).transpose(1, 2) for x in (ks, vs)
    )
