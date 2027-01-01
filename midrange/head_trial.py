"""Race one, two and four KV heads on the same BF16 pages and FA2 inputs."""

import hashlib
import json
import math
import random
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import head_prefill
import torch
from rake_swift import staged

SHAPES = (
    (4032, 4032, 4032),
    (32768, 32768, 4032),
    (48925, 48925, 2304),
    (65536, 65536, 4032),
    (65536, 48925, 4032),
    (65427, 65421, 1024),
)
GROUPS = (4, 2, 1)
ROUNDS = 9
SEED = 277614


def check_copy(cache, m, group):
    """Test each selected head, with padding between physical pages."""
    work, ends = head_prefill.workspace(cache.device, group)
    n = int(m.seq_lens.item())
    pos = torch.arange(n, device=cache.device)
    table = m.block_table[0, pos // staged.PAGE]
    for start in range(0, 4, group):
        work.fill_(float("nan"))
        ends.fill_(-1)
        view = cache[:, start : start + group]
        head_prefill.gather(view, m, work, ends)
        if ends.tolist() != [0, n] or not work[:, n:].isnan().all():
            raise ValueError("Unexpected KV length or overflow")
        source = view[table, :, pos % staged.PAGE]
        for i, values in enumerate(source.split(256, dim=-1)):
            if not torch.equal(work[i, :n], values):
                raise ValueError((n, group, start, i))


@torch.inference_mode()
def main():
    if torch.cuda.get_device_capability() != (8, 6):
        raise RuntimeError("Expected SM86")
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    fmt = {"device": "cuda", "dtype": torch.bfloat16}
    ints = {"device": "cuda", "dtype": torch.int32}
    pages = math.ceil(staged.LIMIT / staged.PAGE)
    cache = torch.randn((pages, 5, staged.PAGE, 512), **fmt)[:, :4]
    table = torch.randperm(pages, **ints).view(1, -1)
    sha = hashlib.sha256(Path(head_prefill.__file__).read_bytes()).hexdigest()
    for size, used, length in SHAPES:
        query = torch.randn((length, 16, 256), **fmt)
        m = SimpleNamespace(
            max_query_len=length,
            max_seq_len=size,
            num_actual_tokens=length,
            block_table=table,
            seq_lens=torch.tensor([used], **ints),
            query_start_loc=torch.tensor([0, length], **ints),
        )
        if not staged.eligible(m, query, cache):
            raise ValueError("Expected the ordinary staging path")
        out = {g: torch.full_like(query, float("nan")) for g in GROUPS}
        jobs = {}
        for group in GROUPS:
            args = (query, cache, m, out[group], 1 / 16)
            if group == 4:
                jobs[group] = partial(staged.prefill, *args)
            else:
                check_copy(cache, m, group)
                jobs[group] = partial(head_prefill.prefill, *args, group)
            for _ in range(2):
                jobs[group]()
            if not torch.equal(out[4], out[group]):
                raise ValueError(
                    ("Changed attention output", size, used, length, group)
                )
        order = list(GROUPS)
        trials = []
        for i in range(ROUNDS):
            if i % 3 == 0:
                rng.shuffle(order)
            else:
                order = order[1:] + order[:1]
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
            for g, clock in zip(order, events[1:], strict=True):
                jobs[g]()
                clock.record()
            events[-1].synchronize()
            trials.append(
                [
                    [g, events[j].elapsed_time(events[j + 1])]
                    for j, g in enumerate(order)
                ]
            )
        if not all(torch.equal(out[g], out[4]) for g in GROUPS):
            raise ValueError("Position in timing round changed the output")
        print(
            json.dumps(
                {
                    "shape": [size, used, length],
                    "trials_ms": trials,
                    "source_sha256": sha,
                    "exact": True,
                    "checked_heads": 4,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
