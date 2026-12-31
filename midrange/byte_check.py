"""Compare the INT8 path to FlashAttention on the very same quantized data."""

import json
from types import SimpleNamespace

import torch
from cache_layout import PAGE, unpack
from rake_swift.mixed import MixedImpl, short
from rake_swift.unpack import LIMIT, N_PAGES
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_per_token_head_quant as write,
)
from vllm.v1.kv_cache_interface import KVQuantMode

SHAPES = (16384, 32948, 49187, 65536, 67584, 131072)
WIDTHS = (3, 4, 5, 7, 8, 9, 10, 16, 32, 63, 64, 65, 80, 127, 128, 129, 513, 3456)
MODE = KVQuantMode.INT8_PER_TOKEN_HEAD


@torch.inference_mode()
def main():
    if LIMIT != 131072 or torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected the 131K comparison on SM86")
    torch.manual_seed(8932)
    fp = {"device": "cuda", "dtype": torch.bfloat16}
    ints = {"device": "cuda", "dtype": torch.int32}
    count = N_PAGES * PAGE
    cache = torch.full((N_PAGES, 4, PAGE, 520), 0, device="cuda", dtype=torch.int8)
    k, v, ks, vs = unpack(cache, split=False)
    table = torch.randperm(N_PAGES, **ints).view(1, -1)
    chunk = PAGE * 3
    for start in range(0, count, chunk):
        size = min(count - start, chunk)
        data = torch.randn((size, 2, 4, 256), **fp)
        write(
            data[:, 0],
            data[:, 1],
            k,
            v,
            ks,
            vs,
            torch.arange(start, start + size, device="cuda"),
            MODE,
        )

    def dequant(raw, scale):
        x = (raw[..., :256].float() * scale[..., None]).to(torch.bfloat16)
        return x[table[0].long()].reshape(count, 4, 256).contiguous()

    ref_k, ref_v = dequant(k, ks), dequant(v, vs)
    impl = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        sliding_window=(-1, -1),
        sinks=None,
        alibi_slopes=None,
        logits_soft_cap=0,
        chunk_lookback=-1,
        num_heads=16,
        num_kv_heads=4,
        head_size=256,
        _kv_quant_mode=MODE,
        _pth_key_value_caches=lambda _: (k, v),
        _k_scale_cache=ks,
        _v_scale_cache=vs,
        scale=1 / 16,
        _reported=True,
    )
    for n in SHAPES:
        for i, q in enumerate(WIDTHS):
            cap = min(67584, n + 91) if i % 2 and n <= 67584 else n
            query = torch.randn((q + 4, 32, 256), **fp)[:, :16]
            out = torch.full((q + 4, 16, 256), 13, **fp)
            left = torch.tensor([0, q], **ints)
            used = torch.tensor([n], **ints)
            args = {
                "cu_seqlens_q": left,
                "max_seqlen_q": q,
                "max_seqlen_k": cap,
                "softmax_scale": 1 / 16,
                "causal": True,
            }
            ref = torch.empty_like(out[:q])
            flash_attn_varlen_func(
                q=query[:q],
                k=ref_k[:cap],
                v=ref_v[:cap],
                out=ref,
                cu_seqlens_k=torch.tensor([0, n], **ints),
                fa_version=2,
                **args,
            )
            split = q <= 9 or (q <= 128 and n <= 67584)
            if split:
                short(
                    q=query[:q],
                    k=k,
                    v=v,
                    out=out[:q],
                    seqused_k=used,
                    block_table=table,
                    window_size=(-1, -1),
                    softcap=0.0,
                    q_descale=None,
                    k_descale=None,
                    v_descale=None,
                    kv_quant_mode=MODE,
                    k_scale_cache=ks,
                    v_scale_cache=vs,
                    **args,
                )
            else:
                m = SimpleNamespace(
                    num_actual_tokens=q,
                    max_query_len=q,
                    max_seq_len=cap,
                    seq_lens=used,
                    query_start_loc=left,
                    block_table=table,
                    causal=True,
                    mm_prefix_range_tensor=None,
                    rswa_prefix_lens=None,
                    rswa_window=None,
                )
                MixedImpl.forward(impl, None, query, None, None, cache, m, out)
            error = out[:q].float() - ref.float()
            rel = (error.norm() / ref.float().norm()).item()
            peak = error.abs().max().item()
            if not (rel < 0.02 and peak < 0.01 and torch.all(out[q:] == 13).item()):
                raise ValueError((n, q, rel, peak))
            print(
                json.dumps(
                    {
                        "size": n,
                        "query": q,
                        "maximum": cap,
                        "split": split,
                        "relative": rel,
                        "max_abs": peak,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
