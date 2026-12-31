"""Check the actual prefill workspace and full attention on shuffled pages."""

import json
import math
from types import SimpleNamespace

import torch
from rake_swift.staged import LIMIT, PAGE, eligible, prefill, workspace
from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected SM86")
    torch.manual_seed(8724)
    fmt = {"device": "cuda", "dtype": torch.bfloat16}
    ints = {"device": "cuda", "dtype": torch.int32}
    total = math.ceil(LIMIT / PAGE)
    # Force a pitch between pages to exercise the stride calculation.
    cache = torch.randn((total, 5, PAGE, 512), **fmt)[:, :4]
    table = torch.randperm(total, **ints).view(1, -1)
    k, v = cache.transpose(1, 2).split(256, dim=-1)
    work, ends = workspace(cache.device)
    for size, n, length in [
        (65536, 65536, 4032),
        (32768, 32768, 2304),
        (65536, 48925, 4032),
        (4032, 4032, 4032),
        (65427, 65421, 1024),
    ]:
        q = torch.randn((length, 16, 256), **fmt)
        seq = torch.tensor([n], **ints)
        starts = torch.tensor([0, length], **ints)
        m = SimpleNamespace(
            max_seq_len=size,
            max_query_len=length,
            num_actual_tokens=length,
            seq_lens=seq,
            query_start_loc=starts,
            block_table=table,
        )
        if not eligible(m, q, cache) or eligible(m, q[:-1], cache):
            raise RuntimeError("Inconsistent staging guard")
        expected = torch.empty_like(q)
        flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            out=expected,
            cu_seqlens_q=starts,
            max_seqlen_q=length,
            seqused_k=seq,
            max_seqlen_k=size,
            softmax_scale=1 / 16,
            causal=True,
            block_table=table,
            fa_version=2,
        )
        out = torch.full_like(q, float("nan"))
        work.fill_(float("nan"))
        prefill(q, cache, m, out, 1 / 16)
        if ends.tolist() != [0, n] or not work[:, n:].isnan().all():
            raise RuntimeError("Unexpected length or write past live KV")
        for i, src in enumerate((k, v)):
            for start in range(0, n, 4096):
                pos = torch.arange(start, min(start + 4096, n), **ints)
                gathered = src[table[0, pos // PAGE], pos % PAGE]
                if not torch.equal(work[i, start : start + len(pos)], gathered):
                    raise RuntimeError("KV copy mismatch")
        relative = (
            (out.float() - expected.float()).norm() / expected.float().norm()
        ).item()
        if relative > 0.005 or not math.isfinite(relative):
            raise RuntimeError(relative)
        print(
            json.dumps(
                {
                    "maximum": size,
                    "length": n,
                    "query": length,
                    "relative": relative,
                    "copy": True,
                    "untouched": True,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
