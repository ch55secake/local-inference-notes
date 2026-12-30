"""Private DFlash loader with shared embeddings and two proposal projections.

Only for the pinned Qwen3.5-4B pair. Verification uses the original loaded
target at all times. The transient placeholders are parameter-free. They must
be replaced by the stock vLLM loader before the first forward pass.
"""

from contextlib import contextmanager
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import fetch


def identity(target, draft):
    lang = (
        target.get_language_model() if hasattr(target, "get_language_model") else target
    )
    head = lang.lm_head
    if (
        head is not lang.model.embed_tokens
        or head is not draft.lm_head
        or head is not draft.model.embed_tokens
        or tuple(head.weight.shape) != (248320, 2560)
        or head.weight.element_size() != 2
        or not head.weight.is_cuda
        or draft.draft_id_to_target_id is not None
        or getattr(draft.config, "logit_scale", 1.0) != 1.0
    ):
        raise RuntimeError("Expected the tied vocabulary of the pinned target")
    return head


def bind(original, location):
    import torch
    from vllm.model_executor.models import qwen3_dflash

    def load(target, config):
        spec = config.speculative_config
        if (
            spec is None
            or spec.method != "dflash"
            or Path(spec.draft_model_config.model).resolve() != location
            or config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
            or config.lora_config is not None
        ):
            raise RuntimeError("Unknown target or draft")
        fetch.metadata(location)
        seen = []

        class Pending(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                if tuple(args[:2]) != (248320, 2560):
                    raise RuntimeError("Unexpected draft embedding dimensions")
                seen.append(self)

            def forward(self, *args, **kwargs):
                raise RuntimeError("Unbound vocabulary layer")

        with (
            patch.object(qwen3_dflash, "VocabParallelEmbedding", Pending),
            patch.object(qwen3_dflash, "ParallelLMHead", Pending),
        ):
            draft = original(target, config)
        if len(seen) != 2 or any(isinstance(m, Pending) for m in draft.modules()):
            raise RuntimeError("vLLM did not replace both deferred vocabulary layers")
        identity(target, draft)
        print(
            "Two deferred vocabulary layers now share the original tied head.",
            flush=True,
        )
        return draft

    return load


class Projection:
    """A single optional draft shortlist, updated only between requests."""

    def __init__(self, target, drafter):
        import bank
        import draft_marlin
        import torch

        self.drafter = drafter
        draft = drafter.model
        self.head = identity(target, draft)
        self.target = target
        self.verify = target.compute_logits
        self.full = draft.compute_logits
        self.native = MethodType(self.baseline, draft)
        self.orders = bank.read_orders()
        self.name = next(iter(self.orders))
        if len(self.orders) != 1 or self.name not in ("output", "english"):
            raise ValueError("Expected a single fixed list")
        order = self.orders[self.name]
        if len(order) != 40960 or min(order) < 0 or max(order) >= bank.TAIL:
            raise RuntimeError("Expected 40,960 ordinary token IDs")
        head, tail = bank.split(order)
        with torch.inference_mode():
            weight = self.head.weight
            self.calls = torch.zeros(2, dtype=torch.int32, device=weight.device)
            self.select = torch.tensor(
                head + tail, device=weight.device, dtype=torch.long
            )
            scores = weight.index_select(0, self.select)
            self.project = draft_marlin.build(scores, len(order), 4)
            del scores
            self.bank = bank.Bank(
                draft,
                drafter.speculative_config,
                self.orders,
                self.project,
                self.select,
                draft_marlin.build,
            )
            self.special = weight[bank.TAIL :]
        self.small = MethodType(self.logits, draft)
        self.mode = "full"

    def baseline(self, draft, x):
        self.calls[0].add_(1)
        return self.full(x)

    def logits(self, draft, x):
        import torch.nn.functional as F

        self.calls[1].add_(1)
        ordinary = self.project(x)
        out = ordinary.new_full((*ordinary.shape[:-1], 248320), -1e4)
        out.index_copy_(-1, self.select, ordinary)
        out[..., 248032:] = F.linear(x, self.special)
        return out

    def activate(self, full):
        owner = self.drafter
        owner.model.compute_logits = self.native if full else self.small
        owner.query_cudagraph_manager = owner._heads[0 if full else 1]
        if (
            owner.model.lm_head is not self.head
            or self.target.compute_logits != self.verify
            or self.head is not identity(self.target, owner.model)
        ):
            raise RuntimeError("Target scoring changed")
        self.mode = "full" if full else "compact"

    def apply(self, arm, ids):
        if arm not in ("full", self.name, self.name + "+input"):
            raise ValueError("Unrecognized projection")
        self.activate(arm == "full")
        return 0 if arm == "full" else self.bank.apply(arm, ids)


@contextmanager
def install(location):
    """Capture full and compact draft paths with the same query inputs."""
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as mod

    cls = mod.DFlashSpeculator
    original_load = cls.load_model
    original_init = cls.init_cudagraph_manager
    original_capture = cls.capture
    active = []

    def load(owner, target_model):
        original_load(owner, target_model)
        if active:
            raise RuntimeError("Multiple DFlash instances")
        owner._projection = Projection(target_model, owner)
        active.append(owner._projection)

    def managers(owner, cudagraph_mode):
        original_init(owner, cudagraph_mode)
        first = owner.query_cudagraph_manager
        original_init(owner, cudagraph_mode)
        second = owner.query_cudagraph_manager
        if first is None or second is None or first is second:
            raise RuntimeError("Expected separate draft graphs")
        owner._heads = (first, second)
        owner._projection.activate(True)

    def capture(owner):
        try:
            for full in (True, False):
                owner._projection.activate(full)
                original_capture(owner)
        finally:
            owner._projection.activate(True)

    with (
        patch.object(mod, "load_dflash_model", bind(mod.load_dflash_model, location)),
        patch.object(cls, "load_model", load),
        patch.object(cls, "init_cudagraph_manager", managers),
        patch.object(cls, "capture", capture),
    ):
        yield active
