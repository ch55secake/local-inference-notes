"""Check the optional launches against stock attention on shuffled pages."""

import itertools
import json
import math
from statistics import median
from types import SimpleNamespace

import torch
from rake_swift.mixed import MixedImpl
from rake_swift.tail import TAIL, attend_tail, eligible
from rake_swift.wide import unified_attention, verify


def delta(label, output, reference):
    ref = reference.float()
    err = output.float() - ref
    relative = (err.norm() / ref.norm()).item()
    peak = err.abs().max().item()
    if not relative < 0.02 or not peak < 0.01:
        raise ValueError((label, relative, peak))
    return {"relative": relative, "max_abs": peak}


def timing(fn, options):
    for _ in range(4):
        fn(**options)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(6):
            fn(**options)
    graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
    events[0].record()
    for event in events[1:]:
        graph.replay()
        event.record()
    events[-1].synchronize()
    return [a.elapsed_time(b) * 1000 / 6 for a, b in itertools.pairwise(events)]


def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected an SM86 GPU")
    torch.manual_seed(10191)
    fmt = {"device": "cuda", "dtype": torch.bfloat16}
    page = 576
    sizes = [32768, 49187, 65536]
    pages = math.ceil(max(sizes) / page)
    cache = torch.randn((pages, 4, page, 512), **fmt)
    k, v = cache.transpose(1, 2).split(256, dim=-1)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).reshape(1, -1)
    scratch = torch.empty((40, 16, 16, 256), device="cuda", dtype=torch.float32)
    peaks = torch.empty((40, 16, 16), device="cuda", dtype=torch.float32)
    totals = torch.empty_like(peaks)
    for size in sizes:
        kv = torch.tensor([size], device="cuda", dtype=torch.int32)
        for length in (5, 7, 9):
            q = torch.randn((length, 16, 256), **fmt)
            out = torch.empty_like(q)
            seq = torch.tensor([0, length], device="cuda", dtype=torch.int32)
            opts = {
                "q": q,
                "k": k,
                "v": v,
                "out": out,
                "cu_seqlens_q": seq,
                "max_seqlen_q": length,
                "seqused_k": kv,
                "max_seqlen_k": size,
                "softmax_scale": 1 / 16,
                "causal": True,
                "window_size": (-1, -1),
                "block_table": table,
                "softcap": 0.0,
                "q_descale": None,
                "k_descale": None,
                "v_descale": None,
                "seq_threshold_3D": 5,
                "num_par_softmax_segments": 16,
                "softmax_segm_output": scratch,
                "softmax_segm_max": peaks,
                "softmax_segm_expsum": totals,
            }
            old = timing(unified_attention, opts)
            reference = out.clone()
            out.fill_(float("nan"))
            new = timing(verify, opts)
            label = {"kind": "verify", "size": size, "query": length}
            print(
                json.dumps(
                    dict(
                        **label,
                        **delta(label, out, reference),
                        stock=old,
                        tuned=new,
                        old_us=median(old),
                        new_us=median(new),
                    )
                ),
                flush=True,
            )

        length = 2304 if size == 49187 else 4032
        q = torch.randn((length, 16, 256), **fmt)
        out = torch.empty_like(q)
        m = SimpleNamespace(
            num_actual_tokens=length,
            max_query_len=length,
            seq_lens=kv,
            block_table=table,
            query_start_loc=torch.tensor([0, length], device="cuda", dtype=torch.int32),
            max_seq_len=size,
            causal=True,
            mm_prefix_range_tensor=None,
            rswa_prefix_lens=None,
            rswa_window=None,
        )
        impl = object.__new__(MixedImpl)
        from vllm.v1.attention.backend import AttentionType

        impl.attn_type = AttentionType.DECODER
        impl.sliding_window = (-1, -1)
        impl.sinks = impl.alibi_slopes = None
        impl.logits_soft_cap = 0
        impl.chunk_lookback = -1
        impl.num_heads, impl.num_kv_heads, impl.head_size = 16, 4, 256
        impl.scale = 1 / 16
        if not eligible(m, q):
            raise ValueError("Unreachable tail")
        MixedImpl.forward(impl, None, q, None, None, cache, m, out)
        reference = out[-TAIL:].clone()
        out.fill_(float("nan"))
        attend_tail(impl, None, q, None, None, cache, m, out)
        label = {"kind": "prefill", "size": size, "query": length}
        print(
            json.dumps(dict(**label, **delta(label, out[-TAIL:], reference))),
            flush=True,
        )


if __name__ == "__main__":
    main()
