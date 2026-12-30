"""Private INT8 cache with a one-layer BF16 workspace for long prompt chunks."""

from typing import ClassVar

import torch
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)

from .unpack import LIMIT, expand, workspace


class ExpandedImpl(TritonAttentionImpl):
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        m = attn_metadata
        if (
            m is None
            or m.max_query_len <= 9
            or m.seq_lens.shape[0] != 1
            or m.max_seq_len > LIMIT
        ):
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                m,
                output,
                output_scale,
                output_block_scale,
            )
        if (
            self.attn_type != AttentionType.DECODER
            or m.causal is not True
            or self.sliding_window != (-1, -1)
            or self.sinks is not None
            or self.alibi_slopes is not None
            or self.logits_soft_cap != 0
            or self.chunk_lookback != -1
            or m.mm_prefix_range_tensor is not None
            or m.rswa_prefix_lens is not None
            or m.rswa_window is not None
            or output_scale is not None
            or output_block_scale is not None
            or (self.num_heads, self.num_kv_heads, self.head_size) != (16, 4, 256)
            or query.dtype != torch.bfloat16
            or not self._is_per_token_head_quant
        ):
            raise ValueError("Unexpected attention settings for the INT8 experiment")
        k, v = self._pth_key_value_caches(kv_cache)
        data, table = workspace(query.device)
        expand(
            k, self._k_scale_cache, m.block_table, m.seq_lens, m.max_seq_len, data[0]
        )
        expand(
            v, self._v_scale_cache, m.block_table, m.seq_lens, m.max_seq_len, data[1]
        )
        n = m.num_actual_tokens
        flash_attn_varlen_func(
            q=query[:n],
            k=data[0],
            v=data[1],
            out=output[:n],
            cu_seqlens_q=m.query_start_loc,
            max_seqlen_q=m.max_query_len,
            seqused_k=m.seq_lens,
            max_seqlen_k=m.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            block_table=table,
            fa_version=2,
        )
        return output


class ExpandedBackend(TritonAttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["int8_per_token_head"]

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return ExpandedImpl
