"""Split the KV dimension for one short follow-up on a long Qwen3.5 file."""

from functools import lru_cache

import torch

from .tiles import configure, private

LIMIT = 128
SPLITS = 16
dispatch = private(configure(64, 32, 4, 2), MAX_3D_QUERY_LEN=LIMIT)


def eligible(m, query, cache):
    # The BF16, decoder, bias and mask checks are shared with MixedImpl.
    return (
        9 < m.max_query_len <= LIMIT
        and 16384 <= m.max_seq_len <= 67584
        and m.max_query_len == m.num_actual_tokens <= query.shape[0]
        and m.query_start_loc.shape == (2,)
        and m.seq_lens.shape == (1,)
        and m.seq_lens.dtype == torch.int32
        and m.block_table.ndim == 2
        and m.block_table.shape[0] == 1
        and m.block_table.shape[1] * 576 >= m.max_seq_len
        and m.block_table.stride(1) == 1
        and query.shape[1:] == (16, 256)
        and cache.shape[1:] == (4, 576, 512)
        and query.device == cache.device == m.block_table.device == m.seq_lens.device
    )


@lru_cache(maxsize=1)
def scratch(device):
    """32.25 MiB shared by sequential calls, separate from persistent KV."""
    shape = (LIMIT, 16, SPLITS)
    return tuple(
        torch.empty((*shape, *cols), device=device, dtype=torch.float32)
        for cols in ((256,), (), ())
    )


def attend(query, cache, m, output, scale):
    n = m.num_actual_tokens
    k, v = cache.transpose(1, 2).split(256, dim=-1)
    partial, peak, totals = scratch(query.device)
    dispatch(
        q=query[:n],
        k=k,
        v=v,
        out=output[:n],
        cu_seqlens_q=m.query_start_loc,
        max_seqlen_q=m.max_query_len,
        seqused_k=m.seq_lens,
        max_seqlen_k=m.max_seq_len,
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        block_table=m.block_table,
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=64,
        num_par_softmax_segments=SPLITS,
        softmax_segm_output=partial,
        softmax_segm_max=peak,
        softmax_segm_expsum=totals,
    )
    return output
