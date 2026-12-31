"""Compare two ways of reading BF16 KV and applying W4 weights during prefill."""

import itertools
import json
import random
from statistics import median

import torch
import triton
import triton.language as tl
from unpack_w4 import expand
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_permute_scales,
)
from vllm.scalar_type import scalar_types
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

FMT = {"dtype": torch.bfloat16, "device": "cuda"}
INT = {"dtype": torch.int32, "device": "cuda"}


def timing(label, methods, rounds=11):
    """Interleave events on the same stream, including all GPU staging work."""
    streams = {}
    outputs = {}
    names = list(methods)
    for name, op in methods.items():
        for _ in range(3):
            result = op()
        outputs[name] = result.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            held = op()
        streams[name] = (graph, held)
        graph.replay()
    reference = outputs[names[0]].float()
    norm = reference.norm()
    diffs = {
        key: ((value.float() - reference).norm() / norm).item()
        for key, value in outputs.items()
    }
    if not all(0 <= error < 0.01 for error in diffs.values()):
        raise ValueError((label, diffs))
    rng = random.Random(428)
    order = []
    for _ in range(rounds):
        order += rng.sample(names, len(names))
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(order) + 1)]
    events[0].record()
    for name, event in zip(order, events[1:], strict=True):
        streams[name][0].replay()
        event.record()
    events[-1].synchronize()
    times = {name: [] for name in names}
    for name, (start, end) in zip(order, itertools.pairwise(events), strict=True):
        times[name].append(start.elapsed_time(end))
    print(
        json.dumps(
            dict(
                **label,
                error=diffs,
                ms=times,
                median={k: median(v) for k, v in times.items()},
            )
        ),
        flush=True,
    )


def mm(k, n):
    # Generate independent quantized codes and scales. Validate every expanded weight.
    packed = torch.randint(-(2**31), 2**31 - 1, (k // 8, n), **INT)
    words = ops.gptq_marlin_repack(packed, k, n, 4)
    scale = torch.rand((k // 32, n), **FMT)
    permuted = marlin_permute_scales(scale, k, n, 32)
    scratch = torch.empty((k, n), **FMT)
    expand(words, permuted, scratch)
    for i in range(8):
        v = (((packed >> (4 * i)) & 15) - 8).to(scratch.dtype)
        if not torch.equal(v * scale.repeat_interleave(4, dim=0), scratch[i::8]):
            raise RuntimeError(f"Matrix expansion failed at offset {i}")
    empty = torch.empty(0, **INT)
    for m in (1152, 4032):
        x = torch.randn((m, k), **FMT)

        def marlin(x=x):
            return apply_gptq_marlin_linear(
                x, words, permuted, empty, None, scalar_types.uint4b8, n, k
            )

        def unpack(x=x):
            return torch.mm(x, expand(words, permuted, scratch))

        def gemm(x=x):
            return torch.mm(x, scratch)

        timing(
            {"kind": "linear", "m": m, "k": k, "n": n},
            {"marlin": marlin, "unpack": unpack, "dense": gemm},
        )


@triton.jit
def _gather(cache, table, data, SIZE: tl.constexpr, PAGE: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    col = tl.arange(0, 512)
    p = tl.load(table + r // PAGE)
    offset = ((p * 4 + h) * PAGE + r % PAGE) * 512
    x = tl.load(cache + offset + col)
    out = (col // 256) * SIZE * 1024 + r * 1024 + h * 256 + col % 256
    tl.store(data + out, x)


def prefill(n, length):
    page = 576
    pages = (n + page - 1) // page
    cache = torch.randn((pages, 4, page, 512), **FMT)
    table = torch.randperm(pages, **INT).reshape(1, -1)
    q = torch.randn((length, 16, 256), **FMT)
    out = torch.empty_like(q)
    keys, values = cache.transpose(1, 2).split(256, dim=-1)
    work = torch.empty((2, n, 4, 256), **FMT)
    cu = torch.tensor([0, n], **INT)
    used = cu[-1:]
    opts = {
        "q": q,
        "out": out,
        "cu_seqlens_q": torch.tensor([0, length], **INT),
        "max_seqlen_q": length,
        "max_seqlen_k": n,
        "softmax_scale": 1 / 16,
        "causal": True,
        "fa_version": 2,
    }

    def paged():
        flash_attn_varlen_func(
            k=keys, v=values, block_table=table, seqused_k=used, **opts
        )
        return out

    def contiguous():
        flash_attn_varlen_func(k=work[0], v=work[1], cu_seqlens_k=cu, **opts)
        return out

    def staged():
        _gather[(n, 4)](cache, table, work, n, page)
        return contiguous()

    timing(
        {"kind": "attention", "tokens": n, "queries": length},
        {"paged": paged, "staged": staged, "dense": contiguous},
        rounds=7,
    )


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected SM86")
    torch.manual_seed(10293)
    for k, n in [
        (2560, 18432),
        (9216, 2560),
        (2560, 12288),
        (4096, 2560),
        (2560, 10240),
    ]:
        mm(k, n)
    for n, length in [
        (4032, 4032),
        (16384, 4032),
        (32768, 4032),
        (48925, 2304),
        (65536, 4032),
        (65536, 1024),
    ]:
        prefill(n, length)


if __name__ == "__main__":
    main()
