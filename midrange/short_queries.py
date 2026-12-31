"""Compare paged, contiguous and split-KV attention for short follow-ups."""

from types import SimpleNamespace

from launch_trial import compare, run
from rake_swift.staged import prefill
from rake_swift.tiles import configure, private
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

QUERIES = (16, 32, 42, 63, 64, 65, 88, 128)


def paged(**opts):
    return flash_attn_varlen_func(
        q=opts["q"],
        k=opts["k"],
        v=opts["v"],
        out=opts["out"],
        cu_seqlens_q=opts["cu_seqlens_q"],
        max_seqlen_q=opts["max_seqlen_q"],
        seqused_k=opts["seqused_k"],
        max_seqlen_k=opts["max_seqlen_k"],
        softmax_scale=opts["softmax_scale"],
        causal=True,
        block_table=opts["block_table"],
        fa_version=2,
    )


def measure(opts, rng, cache):
    def gather(**a):
        m = SimpleNamespace(
            max_seq_len=a["max_seqlen_k"],
            seq_lens=a["seqused_k"],
            block_table=a["block_table"],
            query_start_loc=a["cu_seqlens_q"],
            num_actual_tokens=a["max_seqlen_q"],
            max_query_len=a["max_seqlen_q"],
        )
        return prefill(a["q"], cache, m, a["out"], a["softmax_scale"])

    def variants(length):
        yield "present", paged, 32
        yield "gather", gather, 32
        for rows, tile, warps in (
            (32, 64, 4),
            (64, 32, 4),
            (64, 64, 4),
            (64, 64, 8),
        ):
            dispatch = private(configure(rows, tile, warps, 2), MAX_3D_QUERY_LEN=128)
            for segments in (8, 16, 32):
                label = f"{rows}-{tile}-{warps}-2-{segments}"
                yield label, dispatch, segments

    return compare(opts, rng, testing=variants, baseline=paged, inner=2, repeats=7)


if __name__ == "__main__":
    run(QUERIES, 128, 32, 64, measure)
