"""Time single-layer paged BF16 attention with CUDA events and a fixed cache."""

import argparse
import itertools
import json
import math
import random
from functools import partial
from statistics import median

import torch
from tiles import configure
from vllm.v1.attention.ops.triton_unified_attention import unified_attention


def run(sizes, lengths, repeats, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = "cuda:0"
    dtype = torch.bfloat16
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (8, 6):
        raise RuntimeError("For the SM86 experiment only")
    page_size = 576
    pages = math.ceil(max(sizes) / page_size)
    cache = torch.randn((pages, 4, page_size, 512), device=device, dtype=dtype)
    k, v = cache.transpose(1, 2).split(256, dim=-1)
    table = torch.randperm(pages, device=device, dtype=torch.int32).reshape(1, -1)

    def measure(operation, rounds):
        for _ in range(3):
            operation()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(rounds):
                operation()
        graph.replay()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        events[0].record()
        for e in events[1:]:
            graph.replay()
            e.record()
        events[-1].synchronize()
        return [
            a.elapsed_time(b) * 1000 / rounds for a, b in itertools.pairwise(events)
        ]

    for length in lengths:
        seq = torch.tensor([0, length], device=device, dtype=torch.int32)
        q = torch.randn((length, 16, 256), device=device, dtype=dtype)
        out = torch.empty_like(q)
        scratch = torch.empty((length, 16, 64, 256), device=device, dtype=torch.float32)
        peaks = torch.empty((length, 16, 64), device=device, dtype=torch.float32)
        totals = torch.empty_like(peaks)
        for context in sizes:
            kv = torch.tensor([context], device=device, dtype=torch.int32)
            candidates = [(0, 0, 0, 0, 16)]
            for m in [16] if length <= 4 else [16, 32]:
                for tile, warps, stages in [
                    (16, 4, 3),
                    (16, 4, 2),
                    (32, 4, 2),
                    (32, 4, 3),
                    (32, 8, 2),
                    (64, 4, 2),
                ]:
                    for segments in (16, 32, 64):
                        candidates.append((m, tile, warps, stages, segments))
            rng.shuffle(candidates)
            for m, tile, warps, stages, segments in [(0, 0, 0, 0, 16), *candidates]:
                call = configure(m, tile, warps, stages) if m else unified_attention
                op = partial(
                    call,
                    q=q,
                    k=k,
                    v=v,
                    out=out,
                    cu_seqlens_q=seq,
                    max_seqlen_q=length,
                    seqused_k=kv,
                    max_seqlen_k=context,
                    softmax_scale=1 / 16,
                    causal=True,
                    window_size=(-1, -1),
                    block_table=table,
                    softcap=0.0,
                    q_descale=None,
                    k_descale=None,
                    v_descale=None,
                    seq_threshold_3D=5,
                    num_par_softmax_segments=segments,
                    softmax_segm_output=scratch.view(-1, 16, segments, 256),
                    softmax_segm_max=peaks.view(-1, 16, segments),
                    softmax_segm_expsum=totals.view(-1, 16, segments),
                )
                meta = {
                    "context": context,
                    "length": length,
                    "rows": m,
                    "tile": tile,
                    "warps": warps,
                    "stages": stages,
                    "segments": segments,
                }
                try:
                    us = measure(op, 4 if context > 16384 else 12)
                except Exception as exc:
                    if "out of resource" not in str(exc).lower():
                        raise
                    print(json.dumps(dict(**meta, error="resource limit")), flush=True)
                    continue
                if not m:
                    ref = out.float().clone()
                delta = out.float() - ref
                worst = delta.abs().max().item()
                relative = (delta.norm() / ref.norm()).item()
                if not (relative < 0.02 and worst < 0.01):
                    raise ValueError((meta, worst, relative))
                print(
                    json.dumps(
                        dict(
                            **meta,
                            max_abs=worst,
                            relative=relative,
                            median_us=median(us),
                            us=us,
                        ),
                        separators=(",", ":"),
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[1536, 32768, 130048])
    p.add_argument("--lengths", nargs="+", type=int, default=[1, 5, 4])
    p.add_argument("--seed", default=914177, type=int)
    p.add_argument("--repeats", default=5, type=int)
    opts = p.parse_args()
    run(opts.sizes, opts.lengths, opts.repeats, opts.seed)
