"""Interleave short verification graphs at fixed lengths on one SM86 GPU."""

import gc
import itertools
import json
import math
import random
from statistics import median

import torch
from kernel_check import delta
from rake_swift.tiles import configure, private
from rake_swift.wide import verify
from triton.runtime.errors import OutOfResources

SHAPES = (1536, 32768, 49187, 65536)
QUERIES = (3, 4, 5, 7, 8, 9)
REPEATS = 11
INNER = 6


def variants(query):
    yield "present", verify, 16
    for rows in (16, 32) if query <= 4 else (32, 64) if query == 9 else (32,):
        for tile, warps, stages in (
            (64, 4, 2),
            (32, 4, 2),
            (64, 8, 2),
            (32, 8, 2),
            (64, 4, 1),
        ):
            if rows == 16 and warps == 8:
                continue
            dispatch = private(configure(rows, tile, warps, stages), MAX_3D_QUERY_LEN=9)
            for segments in (32, 64):
                label = f"{rows}-{tile}-{warps}-{stages}-{segments}"
                yield label, dispatch, segments


def options(opts, segments):
    scratch = dict(opts, num_par_softmax_segments=segments)
    for key, cols in (
        ("softmax_segm_output", (256,)),
        ("softmax_segm_max", ()),
        ("softmax_segm_expsum", ()),
    ):
        scratch[key] = opts[key].view(-1, 16, segments, *cols)
        assert scratch[key].shape[0] >= opts["q"].shape[0]
    return scratch


def compare(
    opts, rng, *, testing=variants, baseline=verify, inner=INNER, repeats=REPEATS
):
    length = opts["q"].shape[0]
    present = opts["out"]
    baseline(**opts)
    reference = present.clone()
    graphs, errors, rejected = {}, {}, []
    for tag, fn, segments in testing(length):
        args = options(opts, segments)
        present.fill_(float("nan"))
        try:
            for _ in range(3):
                fn(**args)
        except OutOfResources:
            rejected.append(tag)
            continue
        errors[tag] = delta(tag, present, reference)
        graph = torch.cuda.CUDAGraph()
        # Destroying older CUDA graphs while another stream is being
        # captured invalidates that capture. Collect between shapes only.
        enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.graph(graph):
                for _ in range(inner):
                    fn(**args)
        finally:
            if enabled:
                gc.enable()
        graphs[tag] = graph
        graph.replay()
    keys = list(graphs)
    intervals = {k: [] for k in keys}
    for _ in range(repeats):
        rng.shuffle(keys)
        ticks = [torch.cuda.Event(enable_timing=True) for _ in range(len(keys) + 1)]
        ticks[0].record()
        for key, event in zip(keys, ticks[1:], strict=True):
            graphs[key].replay()
            event.record()
        ticks[-1].synchronize()
        for key, (a, b) in zip(keys, itertools.pairwise(ticks), strict=True):
            intervals[key].append(a.elapsed_time(b) * 1000 / inner)
    for graph in graphs.values():
        graph.reset()
    return {
        "median": {key: median(series) for key, series in intervals.items()},
        "times": intervals,
        "errors": errors,
        "unavailable": rejected,
    }


@torch.inference_mode()
def run(queries, scratch_rows, scratch_segments, threshold, measure):
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected SM86")
    torch.manual_seed(12387)
    rng = random.Random(9876)
    fmt = {"device": "cuda", "dtype": torch.bfloat16}
    ints = {"device": "cuda", "dtype": torch.int32}
    count = math.ceil(max(SHAPES) / 576)
    cache = torch.randn((count, 4, 576, 512), **fmt)
    k, v = cache.transpose(1, 2).split(256, dim=-1)
    table = torch.randperm(count, **ints).view(1, -1)
    shape = (scratch_rows, 16, scratch_segments)
    scratch = torch.empty((*shape, 256), device="cuda", dtype=torch.float32)
    peak = torch.empty(shape, device="cuda", dtype=torch.float32)
    sums = torch.empty_like(peak)
    for n in SHAPES:
        for length in queries:
            gc.collect()
            q = torch.randn((length, 16, 256), **fmt)
            args = {
                "q": q,
                "k": k,
                "v": v,
                "out": torch.empty_like(q),
                "cu_seqlens_q": torch.tensor([0, length], **ints),
                "max_seqlen_q": length,
                "seqused_k": torch.tensor([n], **ints),
                "max_seqlen_k": n,
                "softmax_scale": 1 / 16,
                "causal": True,
                "window_size": (-1, -1),
                "block_table": table,
                "softcap": 0.0,
                "q_descale": None,
                "k_descale": None,
                "v_descale": None,
                "seq_threshold_3D": threshold,
                "num_par_softmax_segments": scratch_segments,
                "softmax_segm_output": scratch,
                "softmax_segm_max": peak,
                "softmax_segm_expsum": sums,
            }
            print(
                json.dumps(dict(size=n, query=length, **measure(args, rng, cache))),
                flush=True,
            )


if __name__ == "__main__":
    run(QUERIES, 48, 16, 6, lambda opts, rng, cache: compare(opts, rng))
