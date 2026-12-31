"""Offer continuations from this prompt on selected greedy vLLM 0.36.0 calls.

Keep MTP's initial forward pass on each step. It writes the verified history
needed if the next request resumes neural drafting from the same cached file.
Only the proposed IDs for the next verification change.
"""

import os
from dataclasses import dataclass
from functools import wraps
from importlib.metadata import version
from inspect import signature
from types import SimpleNamespace


@dataclass
class Route:
    request: str
    width: int
    calls: int = 0


def eligible(req):
    p = req.sampling_params
    if p is None:
        return False
    flags = p.extra_args or {}
    width = flags.get("rake_steps")
    return (
        flags.get("rake_proposal") == "source"
        and not flags.get("rake_quick")
        and type(width) is int
        and width in (6, 7)
        and 16384 <= req.prompt_len <= 67584
        and not req.mm_features
        and p.temperature == 0
        and p.n == 1
        and p.top_p == 1
        and p.top_k in (0, -1)
        and p.min_p == 0
        and p.presence_penalty == p.frequency_penalty == 0
        and p.repetition_penalty == 1
        and p.logprobs is p.prompt_logprobs is None
        and p.structured_outputs is None
        and not (p.watermarking or p.allowed_token_ids or p.bad_words or p.logit_bias)
    )


def route_for(routes, batch, options):
    if (
        not routes
        or batch.num_reqs != 1
        or options.get("dummy_run")
        or options.get("is_profile")
    ):
        return
    item = routes.get(int(batch.idx_mapping_np[0]))
    if (
        item
        and item.request == batch.req_ids[0]
        and options.get("num_speculative_tokens") == item.width
    ):
        return item


def attach(runner):
    from .rake_align import AlignedSpeculator

    cfg = runner.vllm_config
    spec = cfg.speculative_config
    verify = runner.rejection_sampler
    if (
        spec.num_speculative_tokens != 8
        or spec.rejection_sample_method != "block"
        or spec.draft_sample_method != "probabilistic"
        or runner.pcp_manager is not None
        or runner.adaptive_verification is not None
        or runner.num_speculative_steps != 8
        or not verify.use_block_verification
        or verify.fly_window_size
        or verify.watermark_key is not None
    ):
        raise RuntimeError(
            "Source proposals require the eight-slot greedy block verifier"
        )
    sizes = SimpleNamespace(
        scheduler_config=cfg.scheduler_config,
        model_config=cfg.model_config,
        speculative_config=SimpleNamespace(
            num_speculative_tokens=8, prompt_lookup_min=1, prompt_lookup_max=5
        ),
    )
    lookup = AlignedSpeculator(sizes, runner.device, runner.req_states)
    lookup.max_n = 12
    return lookup


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("Source proposals require vLLM 0.36.0")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    add = GPUModelRunner.add_requests
    propose = MTPSpeculator.propose
    finish = MTPSpeculator.on_requests_finished
    if getattr(propose, "_rake_source", False):
        return
    if (
        tuple(signature(add).parameters) != ("self", "scheduler_output")
        or tuple(signature(finish).parameters) != ("self", "finished_req_ids")
        or "num_speculative_tokens" not in signature(propose).parameters
    ):
        raise RuntimeError("Unexpected MTP request lifecycle")
    trace = os.getenv("RAKE_TRACE_PROPOSALS") == "1"

    @wraps(add)
    def assigned(self, scheduler_output):
        result = add(self, scheduler_output)
        owner = self.speculator
        if type(owner) is not MTPSpeculator or not scheduler_output.scheduled_new_reqs:
            return result
        if not hasattr(owner, "_rake_routes"):
            owner._rake_routes = {}
        for req in scheduler_output.scheduled_new_reqs:
            slot = self.req_states.req_id_to_index[req.req_id]
            # A resumed or newly allocated slot must never inherit a route.
            owner._rake_routes.pop(slot, None)
            if eligible(req):
                if not hasattr(owner, "_rake_lookup"):
                    owner._rake_lookup = attach(self)
                k = req.sampling_params.extra_args["rake_steps"]
                owner._rake_routes[slot] = Route(req.req_id, k)
        return result

    @wraps(propose)
    def selected(self, input_batch, *args, **kw):
        item = route_for(getattr(self, "_rake_routes", None), input_batch, kw)
        if item is None:
            return propose(self, input_batch, *args, **kw)
        # The target has already advanced the token history. Update the
        # neural draft's KV cache too, without its later proposal steps.
        # Greedy verification accepts exactly target argmax matches.
        propose(self, input_batch, *args, **{**kw, "num_speculative_tokens": 1})
        ids = self._rake_lookup.propose(input_batch, *args, **kw)
        item.calls += 1
        return ids

    @wraps(finish)
    def finished(self, finished_req_ids):
        routes = getattr(self, "_rake_routes", None)
        if routes and finished_req_ids:
            for idx, item in list(routes.items()):
                if item.request in finished_req_ids:
                    if trace:
                        print("Source proposals", item.width, item.calls, flush=True)
                    del routes[idx]
        return finish(self, finished_req_ids)

    selected._rake_source = True
    GPUModelRunner.add_requests = assigned
    MTPSpeculator.propose = selected
    MTPSpeculator.on_requests_finished = finished
