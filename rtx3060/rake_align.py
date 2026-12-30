"""Copy a nearby source continuation after small edits, then verify with vLLM.

This optional process-local plugin targets the v0.36.0 V2 speculator API.
Only the current request's prompt supplies draft tokens. The last few
output tokens are used as a query. Every proposal goes through the normal
model and greedy rejection sampler, including fallback padding.
"""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator


class AlignedConfig(NgramSpeculatorConfig):
    speculator_class = "rake_align.AlignedSpeculator"


class GapConfig(AlignedConfig):
    speculator_class = "rake_align.GapSpeculator"


@triton.jit
def _rank(
    tokens,
    stride,
    rows,
    length,
    prompt,
    sampled,
    ranks,
    nblocks,
    width: tl.constexpr,
    window: tl.constexpr,
    gaps: tl.constexpr,
):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    r = tl.load(rows + b).to(tl.int64)
    size = tl.load(length + r)
    source = tl.load(prompt + r)
    valid = (tl.load(sampled + b) > 0) & (size > source)
    if (tile * width >= source) | (valid == 0):
        tl.store(ranks + b * nblocks + tile, 0)
        return

    # Each lane scores a different possible boundary in the prompt.
    # A few substitutions or punctuation changes can interrupt an exact
    # suffix. Favor the recent tokens, but retain evidence before a gap.
    pos = tile * width + tl.arange(0, width)
    points = tl.full((width,), 0, tl.int32)
    start = tokens + r * stride
    for i in tl.static_range(1, window + 1):
        enabled = (size - i >= source) & (pos >= i) & (pos < source)
        a = tl.load(start + size - i, mask=(size - i >= source), other=-1)
        x = tl.load(start + pos - i, mask=enabled, other=-2)
        points += tl.where(enabled & (a == x), 2 + 4 * (i <= 3) + 2 * (i <= 1), 0)
    if gaps:
        # Permit one insertion or deletion of one or two tokens in the
        # source alignment. Charge a penalty for opening a gap. Only use a
        # shifted match when at least one recent token agrees at this boundary.
        for delta in tl.static_range(-2, 3):
            if delta != 0:
                direct = tl.full((width,), 0, tl.int32)
                shifted = tl.full((width,), -100, tl.int32)
                for i in tl.static_range(1, window + 1):
                    valid_i = (size - i >= source) & (pos < source)
                    enabled = valid_i & (pos >= i)
                    a = tl.load(start + size - i, mask=(size - i >= source), other=-1)
                    x = tl.load(start + pos - i, mask=enabled, other=-2)
                    offset = pos - i + delta
                    can_shift = valid_i & (offset >= 0) & (offset < pos)
                    y = tl.load(start + offset, mask=can_shift, other=-2)
                    cost = 3 + delta * delta
                    enter = tl.where(direct > 0, direct - cost, -100)
                    weight = 2 + 4 * (i <= 3) + 2 * (i <= 1)
                    shifted = tl.maximum(shifted, enter) + tl.where(
                        can_shift & (y == a), weight, 0
                    )
                    direct += tl.where(enabled & (x == a), weight, 0)
                points = tl.maximum(points, shifted)
    # On ties, favor the later passage. Use 64 bits for the packed score.
    ranked = tl.where(points > 0, points.to(tl.int64) * stride + pos, 0)
    tl.store(ranks + b * nblocks + tile, tl.max(ranked, axis=0))


@triton.jit
def _read(
    tokens,
    stride,
    rows,
    prompt,
    previous,
    ranks,
    out,
    nblocks,
    scan: tl.constexpr,
    k: tl.constexpr,
    lanes: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.load(rows + b).to(tl.int64)
    source = tl.load(prompt + r)
    offsets = tl.arange(0, scan)
    rank = tl.max(
        tl.load(ranks + b * nblocks + offsets, mask=offsets < nblocks, other=0), axis=0
    )
    j = tl.arange(0, lanes)
    pos = rank % stride + j
    keep = (rank > 0) & (pos < source) & (j < k)
    value = tl.load(tokens + r * stride + pos, mask=keep, other=0)
    pad = tl.load(previous + r)
    tl.store(out + b * k + j, tl.where(keep, value, pad), mask=j < k)


class AlignedSpeculator(NgramGPUSpeculator):
    allow_gaps = False

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        *args,
        dummy_run=False,
        **kwargs,
    ):
        n = input_batch.num_reqs
        if dummy_run or not n:
            return self.drafts[:n]
        state = self.req_states
        history = state.all_token_ids.gpu
        stride = history.stride(0)
        rows = input_batch.idx_mapping
        k = self.num_speculative_steps
        _rank[(n, self.n_blocks)](
            history,
            stride,
            rows,
            state.total_len.gpu,
            state.prompt_len.gpu,
            num_sampled,
            self.scratch,
            self.n_blocks,
            self.block_l,
            self.max_n,
            self.allow_gaps,
            num_warps=4,
        )
        _read[(n,)](
            history,
            stride,
            rows,
            state.prompt_len.gpu,
            last_sampled.view(-1),
            self.scratch,
            self.drafts,
            self.n_blocks,
            triton.next_power_of_2(self.n_blocks),
            k,
            triton.next_power_of_2(k),
            num_warps=1,
        )
        return self.drafts[:n]


class GapSpeculator(AlignedSpeculator):
    allow_gaps = True
