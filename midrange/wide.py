"""Opt-in split-KV launches for groups of five to nine verified tokens."""

from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

from .draft import DRAFT, DraftBackend, DraftImpl
from .tiles import configure, private

# Override the dispatcher only in these private functions, never globally.
wide = configure(32, 64, 4, 2)
nine = private(wide, MAX_3D_QUERY_LEN=9)


def verify(**args):
    q = args["q"]
    length = args["max_seqlen_q"]
    if (
        not 5 <= length <= 9
        or args["num_par_softmax_segments"] != 16
        or args["softmax_segm_max"] is None
        or args["softmax_segm_max"].shape[0] < 2 * q.shape[0]
        or q.shape[1:] != (16, 256)
        or args["k"].shape[2:] != (4, 256)
    ):
        return unified_attention(**args)
    args["num_par_softmax_segments"] = 32
    for key, cols in (
        ("softmax_segm_output", (256,)),
        ("softmax_segm_max", ()),
        ("softmax_segm_expsum", ()),
    ):
        args[key] = args[key].view(-1, 16, 32, *cols)
    return (nine if length == 9 else wide)(**args)


class WideImpl(DraftImpl):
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
        run = (
            self._verify
            if attn_metadata is not None
            and layer.layer_name != DRAFT
            and 5 <= attn_metadata.max_query_len <= 9
            else super().forward
        )
        return run(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )


class WideBackend(DraftBackend):
    @staticmethod
    def get_impl_cls():
        return WideImpl
