"""Select the first page and recent pages for one-layer MTP attention reads."""

from copy import copy

import torch


def recent(m, page, keep):
    """Keep page zero, at least keep full past pages and every query position.

    RoPE has already been applied. Keep the saved K/V and the worker's slot
    mappings intact. The dense target sees the original metadata and pages.
    """
    q = m.max_query_len
    if page != 576 or not 1 <= q <= 9 or keep < 1:
        raise ValueError("Unexpected MTP page layout")
    table = m.block_table
    if table.ndim != 2 or table.shape[0] != m.seq_lens.shape[0]:
        raise ValueError("Incompatible page table")
    # Queries can straddle two pages. Extra entries beyond seq_lens are ignored.
    n = min(table.shape[1], keep + 3)
    full = torch.div(m.seq_lens - q, page, rounding_mode="floor")
    skip = torch.clamp_min(full - 1 - keep, 0)
    ids = torch.arange(n, device=table.device, dtype=torch.long)
    idx = torch.where(ids == 0, 0, ids + skip[:, None])
    clipped = copy(m)
    clipped.block_table = torch.gather(
        table, 1, torch.clamp_max(idx, table.shape[1] - 1)
    )
    clipped.seq_lens = m.seq_lens - skip * page
    clipped.max_seq_len = min(n * page, m.max_seq_len)
    return clipped
