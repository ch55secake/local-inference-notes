"""SM86 launch for five to eight short queries on the BF16 mixed backend."""

from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

from .mixed import MixedBackend, MixedImpl
from .tiles import configure, private

_wide = configure(32, 64, 4, 2)


def verify(**args):
    # The scratch belongs to the metadata builder. For small verification
    # batches reshape it without adding memory or changing any shared object.
    q = args["q"]
    if (
        not 5 <= args["max_seqlen_q"] <= 8
        or args["num_par_softmax_segments"] != 16
        or args["softmax_segm_max"] is None
        or args["softmax_segm_max"].shape[0] < 2 * q.shape[0]
        or q.shape[1:] != (16, 256)
        or args["k"].shape[2:] != (4, 256)
    ):
        return unified_attention(**args)
    args["num_par_softmax_segments"] = 32
    args["softmax_segm_output"] = args["softmax_segm_output"].view(-1, 16, 32, 256)
    args["softmax_segm_max"] = args["softmax_segm_max"].view(-1, 16, 32)
    args["softmax_segm_expsum"] = args["softmax_segm_expsum"].view(-1, 16, 32)
    return _wide(**args)


class TunedImpl(MixedImpl):
    _verify = private(TritonAttentionImpl.forward, unified_attention=verify)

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
        run = (
            self._verify
            if m is not None and 5 <= m.max_query_len <= 8
            else super().forward
        )
        return run(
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


class TunedBackend(MixedBackend):
    @staticmethod
    def get_impl_cls():
        return TunedImpl
