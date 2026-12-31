"""Test the candidate split-KV path with shuffled pages and padded views."""

import json
import math
from types import SimpleNamespace

import torch
from kernel_check import delta
from rake_swift import followup
from short_queries import paged

SIZES = (16384, 32883, 49187, 65536, 67584)
COUNTS = (10, 11, 16, 17, 31, 32, 42, 47, 48, 49, 63, 64, 65, 81, 105, 127, 128)


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected SM86")
    torch.manual_seed(23477)
    fp = {"device": "cuda", "dtype": torch.bfloat16}
    ints = {"device": "cuda", "dtype": torch.int32}
    count = math.ceil(max(SIZES) / 576) + 2
    cache = torch.randn((count, 4, 576, 512), **fp)
    k, v = cache.transpose(1, 2).split(256, dim=-1)
    table = torch.randperm(count, **ints).view(1, -1)
    for n in SIZES:
        lengths = torch.tensor([n], **ints)
        for i, q in enumerate(COUNTS):
            m = SimpleNamespace(
                num_actual_tokens=q,
                max_query_len=q,
                query_start_loc=torch.tensor([0, q], **ints),
                block_table=table,
                seq_lens=lengths,
                max_seq_len=min(67584, n + 121) if i % 2 else n,
            )
            # Use noncontiguous input rows and preserve an unused output tail.
            query = torch.randn((q + 4, 32, 256), **fp)[:, :16]
            out = torch.full((q + 4, 16, 256), 13, **fp)
            ref = torch.empty_like(out[:q])
            paged(
                q=query[:q],
                k=k,
                v=v,
                out=ref,
                cu_seqlens_q=m.query_start_loc,
                max_seqlen_q=q,
                seqused_k=m.seq_lens,
                max_seqlen_k=n,
                softmax_scale=1 / 16,
                block_table=table,
            )
            if not followup.eligible(m, query, cache):
                raise ValueError((n, q))
            followup.attend(query, cache, m, out, 1 / 16)
            if not torch.all(out[q:] == 13).item():
                raise ValueError("Overwrote padding")
            err = delta(f"{n}-{q}", out[:q], ref)
            print(
                json.dumps(dict(size=n, query=q, maximum=m.max_seq_len, **err)),
                flush=True,
            )
            m.max_seq_len = 16383
            if followup.eligible(m, query, cache):
                raise ValueError("Accepted a short prompt")
            m.max_seq_len = 67585
            if followup.eligible(m, query, cache):
                raise ValueError("Accepted an out-of-range prompt")
            m.max_seq_len = n
            m.query_start_loc = torch.tensor([0, 1, q], **ints)
            if followup.eligible(m, query, cache):
                raise ValueError("Accepted a batch")


if __name__ == "__main__":
    main()
