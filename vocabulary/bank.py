"""Switch proposal rows between serial requests, keeping captured buffer addresses fixed.

Only for the single-process, single-stream experiment. No HTTP route or inference
server imports this module. A prepared bank belongs to exactly one vLLM engine.
"""

import json
from collections import Counter
from pathlib import Path

TAIL = 248032
SLOTS = 256
ACTIVE = None


def split(order, slots=SLOTS):
    if len(set(order)) != len(order) or len(order) % 256 or not 0 < slots <= len(order):
        raise ValueError("Invalid list length or repeated IDs")
    if any(type(t) is not int or not 0 <= t < TAIL for t in order):
        raise ValueError("Expected ordinary vocabulary IDs")
    return sorted(order[:-slots]), list(order[-slots:])


def additions(common, reserved, prompt):
    """Fill reserved rows with prompt pieces, preserving all other IDs."""
    if not prompt:
        return reserved
    counts = Counter(
        t for t in prompt if type(t) is int and 0 <= t < TAIL and t not in common
    )
    if not counts:
        return reserved
    limit = len(reserved)
    first = [t for t, _ in counts.most_common(limit)]
    if len(first) < limit:
        first.extend(t for t in reserved if t not in counts)
    return first[:limit]


def packed_tail(weight):
    """Same 32-wide group quantizer and Marlin permutation as the static builder."""
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_permute_scales,
    )

    if (
        weight.shape != (SLOTS, 2560)
        or weight.requires_grad
        and torch.is_grad_enabled()
    ):
        raise ValueError("Unexpected dynamic rows")
    width = weight.shape[1]
    groups = weight.reshape(-1, width // 32, 32).float()
    low, high = torch.aminmax(groups, dim=-1, keepdim=True)
    scales = torch.maximum(-low / 8, high / 7).clamp_min_(1e-6).to(weight.dtype)
    q = (groups / scales).round_().clamp_(-8, 7).int()
    shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int32)
    raw = (
        ((q.reshape(SLOTS, -1, 8) + 8) << shifts)
        .sum(-1, dtype=torch.int32)
        .t()
        .contiguous()
    )
    tiles = ops.gptq_marlin_repack(raw, width, SLOTS, 4)
    s = marlin_permute_scales(scales.squeeze(-1).t().contiguous(), width, SLOTS, 32)
    return tiles, s


class Bank:
    def __init__(self, draft, spec, orders, active, select, build):
        import torch

        if (
            spec.rejection_sample_method != "block"
            or spec.draft_sample_method != "probabilistic"
            or spec.draft_temperature_scale != 0.8
        ):
            raise ValueError("This benchmark uses normal verification")
        self.weight = draft.lm_head.weight
        self.packed, self.scale = active.storage
        self.select = select
        self.options = {}
        self.single = len(orders) == 1
        for index, (name, order) in enumerate(orders.items()):
            head, rest = split(order)
            ids = torch.tensor(head + rest, dtype=torch.long, device=select.device)
            assert ids.shape == select.shape
            if not index:
                if not torch.equal(select, ids):
                    raise RuntimeError("The live head differs from its rank file")
                if self.single:
                    # There is no other full matrix to swap in. Preserve just
                    # the original dynamic rows for the static control.
                    p = self.packed[:, -2 * SLOTS :].clone()
                    s = self.scale[:, -SLOTS:].clone()
                else:
                    p, s = self.packed.clone(), self.scale.clone()
            else:
                new = build(self.weight.index_select(0, ids), len(order), 4)
                p, s = new.storage
                del new
            # Require exact identity, including packing convention, for known rows.
            a, b = packed_tail(self.weight.index_select(0, ids[-SLOTS:]))
            if not torch.equal(p[:, -2 * SLOTS :], a) or not torch.equal(
                s[:, -SLOTS:], b
            ):
                raise RuntimeError("Dynamic packing differs from the reference builder")
            self.options[name] = (frozenset(head), rest, p, s, ids)
        self.current = None

    def apply(self, name, prompt):
        import torch

        key = name.removesuffix("+input")
        head, rest, p, s, ids = self.options[key]
        if not self.single and self.current != key:
            self.packed.copy_(p)
            self.scale.copy_(s)
            self.select.copy_(ids)
            self.current = key
        if name == key:
            # Always restore the static tail after a previous adaptive request.
            self.packed[:, -2 * SLOTS :].copy_(p[:, -2 * SLOTS :])
            self.scale[:, -SLOTS:].copy_(s[:, -SLOTS:])
            self.select[-SLOTS:].copy_(ids[-SLOTS:])
            return 0
        slots = additions(head, rest, prompt)
        t = torch.tensor(slots, dtype=torch.long, device=self.select.device)
        a, b = packed_tail(self.weight.index_select(0, t))
        self.packed[:, -2 * SLOTS :].copy_(a)
        self.scale[:, -SLOTS:].copy_(b)
        self.select[-SLOTS:].copy_(t)
        return len(set(slots) - set(rest))


def read_orders():
    return json.loads((Path(__file__).resolve().parent / "orders.json").read_text())


def install(draft, spec, orders, compact, select, build):
    global ACTIVE
    if ACTIVE is not None:
        raise RuntimeError("Only one model supported")
    ACTIVE = Bank(draft, spec, orders, compact, select, build)
