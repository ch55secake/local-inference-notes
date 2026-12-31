"""Restrict unused MTP *output* rows of a long, single-request prefill.

This extension requires one draft layer. The paged K/V writes are separate
from attention and include every input token. The next draft call uses the
sampled hidden row, never the preceding attention output rows.
"""

from copy import copy

import torch

from .mixed import MixedImpl

TAIL = 16  # More than one sample row and all eight possible rejections.


def eligible(m, query):
    return (
        m is not None
        and m.num_actual_tokens > 128
        and m.max_query_len == m.num_actual_tokens == query.shape[0]
        and m.query_start_loc.shape == (2,)
        and m.seq_lens.shape == (1,)
        and m.block_table.shape[0] == 1
    )


def attend_tail(impl, layer, query, key, value, kv_cache, m, output):
    # Query zero of the suffix attends through KV position (length - TAIL).
    # FlashAttention 2 aligns a causal mask at the lower right.
    shortened = copy(m)
    shortened.num_actual_tokens = shortened.max_query_len = TAIL
    shortened.query_start_loc = torch.arange(
        0, 2 * TAIL, TAIL, dtype=m.query_start_loc.dtype, device=query.device
    )
    output[:-TAIL].zero_()
    MixedImpl.forward(
        impl, layer, query[-TAIL:], key, value, kv_cache, shortened, output[-TAIL:]
    )
    return output
