"""Private Qwen3.5-4B backend for the 32K–65K INT8 comparison."""

from typing import ClassVar

import torch
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

from .followup import dispatch, scratch
from .tiles import configure, private
from .unpack import LIMIT, expand, workspace

# Use the native inline scale layout throughout, including writes and copies.
small = private(configure(16, 32, 4, 2), MAX_3D_QUERY_LEN=9)
wide = private(configure(32, 32, 4, 2), MAX_3D_QUERY_LEN=9)


def short(**args):
    q = args["q"]
    n = args["max_seqlen_q"]
    if (
        args["kv_quant_mode"] != KVQuantMode.INT8_PER_TOKEN_HEAD
        or args["k"].shape[1:] != (1152, 4, 260)
        or q.shape[1:] != (16, 256)
    ):
        raise ValueError("Unexpected INT8 query layout")
    if 3 <= n <= 9 and q.shape[0] <= 64:
        segments = 32
        launch = small if n <= 4 else wide
    elif (
        9 < n <= 128
        and 16384 <= args["max_seqlen_k"] <= 67584
        and args["seqused_k"].shape == (1,)
        and q.shape[0] == n
    ):
        segments = 16
        launch = dispatch
    else:
        return unified_attention(**args)
    args["num_par_softmax_segments"] = segments
    args["seq_threshold_3D"] = 64
    for key, tensor in zip(
        ("softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum"),
        scratch(q.device),
        strict=True,
    ):
        args[key] = tensor.view(-1, 16, segments, *tensor.shape[3:])
    return launch(**args)


class MixedImpl(TritonAttentionImpl):
    _short = private(TritonAttentionImpl.forward, unified_attention=short)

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
            or (m.max_query_len <= 128 and 16384 <= m.max_seq_len <= 67584)
        ):
            return self._short(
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
        if m.seq_lens.shape != (1,) or m.max_seq_len > LIMIT:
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
            or self._kv_quant_mode != KVQuantMode.INT8_PER_TOKEN_HEAD
        ):
            raise ValueError("Unexpected attention settings for INT8 prefill")
        k, v = self._pth_key_value_caches(kv_cache)
        data, _ = workspace(query.device)
        expand(
            k, self._k_scale_cache, m.block_table, m.seq_lens, m.max_seq_len, data[0]
        )
        expand(
            v, self._v_scale_cache, m.block_table, m.seq_lens, m.max_seq_len, data[1]
        )
        if not getattr(self, "_reported", False):
            self._reported = True
            print("Contiguous INT8 prefill", layer.layer_name, flush=True)
        n = m.num_actual_tokens
        flash_attn_varlen_func(
            q=query[:n],
            k=data[0].view(-1, 4, 256)[: m.max_seq_len],
            v=data[1].view(-1, 4, 256)[: m.max_seq_len],
            out=output[:n],
            cu_seqlens_q=m.query_start_loc,
            max_seqlen_q=m.max_query_len,
            cu_seqlens_k=torch.cat((m.query_start_loc[:1], m.seq_lens)),
            max_seqlen_k=m.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            fa_version=2,
        )
        return output


class MixedBackend(TritonAttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["int8_per_token_head"]

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return MixedImpl
