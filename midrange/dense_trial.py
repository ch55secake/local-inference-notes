"""Time exact-shape BF16 attention alternatives on already gathered prefill data."""

import json
import random
import time
from importlib.metadata import version

import torch
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

SEED = 937128
SHAPES = (
    (4032, 4032),
    (16384, 4032),
    (32768, 4032),
    (48925, 2304),
    (65536, 4032),
    (65536, 1024),
)
ROUNDS = 9


def compare(n, m):
    fmt = {"dtype": torch.bfloat16, "device": "cuda"}
    q = torch.randn((m, 16, 256), **fmt)
    k, v = torch.randn((2, n, 4, 256), **fmt).unbind()
    kh, vh = (x.transpose(0, 1).contiguous() for x in (k, v))
    ends = [
        torch.tensor([0, size], dtype=torch.int32, device="cuda") for size in (m, n)
    ]
    out = torch.empty_like(q)

    def fa(heads_first=False):
        key, val = (kh.transpose(0, 1), vh.transpose(0, 1)) if heads_first else (k, v)
        flash_attn_varlen_func(
            q=q,
            k=key,
            v=val,
            out=out,
            cu_seqlens_q=ends[0],
            cu_seqlens_k=ends[1],
            max_seqlen_q=m,
            max_seqlen_k=n,
            causal=True,
            softmax_scale=0.0625,
            fa_version=2,
        )
        return out

    def single(heads_first=False):
        from flashinfer.prefill import single_prefill_with_kv_cache

        key, val = (kh, vh) if heads_first else (k, v)
        return single_prefill_with_kv_cache(
            q,
            key,
            val,
            causal=True,
            kv_layout="HND" if heads_first else "NHD",
            use_fp16_qk_reduction=False,
            sm_scale=0.0625,
            backend="fa2",
        )

    def cudnn():
        from cudnn import sdpa_torch

        result = sdpa_torch(
            q.transpose(0, 1).unsqueeze(0),
            kh.unsqueeze(0),
            vh.unsqueeze(0),
            is_causal=True,
            causal_bottom_right=True,
            scale=0.0625,
        )
        return result.squeeze(0).transpose(0, 1).contiguous()

    methods = {
        "vllm": fa,
        "vllm_heads": lambda: fa(True),
        "flashinfer": single,
        "flashinfer_heads": lambda: single(True),
        "cudnn_heads": cudnn,
    }
    reference = fa().float()
    norm = reference.norm()
    runs = {}
    for name, op in methods.items():
        began = time.monotonic()
        record = {"method": name, "length": n, "query": m}
        try:
            value = op()
            if value.dtype != torch.bfloat16 or value.shape != q.shape:
                raise ValueError("Unexpected output type or shape")
            err = value.float() - reference
            relative = float(err.norm() / norm)
            peak = float(err.abs().max())
            if not relative < 0.01:
                raise ValueError(f"Output outside tolerance {relative} {peak}")
            for _ in range(2):
                op()
            torch.cuda.synchronize()
        except Exception as exc:
            if name == "vllm":
                raise
            torch.cuda.synchronize()
            # No exception text in the public trace. A compiler may print local paths.
            import sys

            print(
                name,
                n,
                m,
                type(exc).__name__,
                str(exc)[:550],
                file=sys.stderr,
                flush=True,
            )
            print(json.dumps({**record, "unavailable": type(exc).__name__}), flush=True)
            continue
        runs[name] = {
            **record,
            "relative": relative,
            "maximum": peak,
            "warmup_s": round(time.monotonic() - began, 4),
            "times": [],
        }
    order = list(runs)
    rng = random.Random(SEED + n + m)
    for _ in range(ROUNDS):
        rng.shuffle(order)
        for name in order:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            value = methods[name]()
            b.record()
            b.synchronize()
            runs[name]["times"].append(round(a.elapsed_time(b), 5))
    for row in runs.values():
        print(json.dumps(row), flush=True)


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected SM86")
    print(
        json.dumps(
            {
                "seed": SEED,
                "rounds": ROUNDS,
                "torch": torch.__version__,
                "packages": {
                    p: version(p)
                    for p in (
                        "vllm",
                        "flashinfer-python",
                        "nvidia-cudnn-frontend",
                        "nvidia-cudnn-cu13",
                    )
                },
            }
        ),
        flush=True,
    )
    torch.manual_seed(SEED)
    for n, m in SHAPES:
        compare(n, m)


if __name__ == "__main__":
    main()
