"""FlashAttention 2 for prompt chunks and vLLM Triton for short queries.

This private backend is only for Qwen3.5-4B on vLLM 0.36.0. Triton owns
metadata, graph capture, page layout and all cache updates. Both kernels
read the same paged BF16 keys and values, including any prefix hit.
"""

from typing import ClassVar

import torch
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)


class MixedImpl(TritonAttentionImpl):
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
        if m is None or m.max_query_len <= 9:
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
            or kv_cache.dtype != torch.bfloat16
            or query.dtype != torch.bfloat16
            or kv_cache.ndim != 4
            or kv_cache.shape[1] != 4
            or kv_cache.shape[3] != 512
            or kv_cache.shape[2] % 16
        ):
            raise ValueError(
                "Unsupported attention geometry for the BF16 Qwen3.5-4B profile."
            )
        n = m.num_actual_tokens
        k, v = kv_cache.transpose(1, 2).split(256, dim=-1)
        flash_attn_varlen_func(
            q=query[:n],
            k=k,
            v=v,
            out=output[:n],
            cu_seqlens_q=m.query_start_loc,
            max_seqlen_q=m.max_query_len,
            seqused_k=m.seq_lens,
            max_seqlen_k=m.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            block_table=m.block_table,
            fa_version=2,
        )
        return output


class MixedBackend(TritonAttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return MixedImpl
