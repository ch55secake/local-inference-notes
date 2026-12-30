"""Opt-in MTP lookahead experiment for a single local vLLM 0.36.0 instance."""

from collections import deque
from functools import wraps
from importlib.metadata import version
from inspect import signature

# Capture each query length under vLLM's own dynamic scheduling implementation.
# The larger server defaults to four on a single stream. Batched requests
# use the schedule declared at startup on both servers.
SCHEDULE = [[1, 1, 4], [2, 2, 3], [3, 4, 2]]
LONG = [[1, 1, 8], [2, 2, 6], [3, 3, 4], [4, 4, 2]]
LOOKUP = {4: [0, 4, 3, 2, 2], 8: [0, 8, 6, 4, 2]}


AUTO = -1


def adaptive_width(request):
    """Count steps producing both early drafts and a bonus or later token.

    Keep only a bounded set of binary observations on the request object.
    Never inspect token identities or keep state across requests.
    """
    total = request.num_output_tokens
    state = getattr(request, "_rake_history", None)
    if state is None:
        state = (total, deque(maxlen=32))
    last, hits = state
    advance = total - last
    if advance < 0 or advance > 9:
        hits.clear()
    elif last and advance:
        hits.append(advance >= 3)
    request._rake_history = (total, hits)
    if len(hits) < 8:
        return 4
    ratio = (2 + sum(hits)) / (4 + len(hits))
    low = 0.38 if request.sampling_params.temperature < 0.01 else 0.30
    if ratio < low:
        return 2
    if ratio >= 0.70:
        return 8
    if ratio >= 0.62:
        return 6
    return 4


def select(owner, batch):
    ids = batch.num_scheduled_tokens
    if len(ids) != 1 or batch.skip_drafts:
        return
    req = owner.requests[next(iter(ids))]
    params = req.sampling_params
    settings = getattr(params, "extra_args", None) or {}
    k = settings.get("rake_steps")
    if (
        owner.num_spec_tokens == 8
        and type(k) is int
        and k == AUTO
        and not settings.get("rake_quick")
    ):
        k = adaptive_width(req)
    if owner.num_spec_tokens == 8 and (
        type(k) is not int or k not in (2, 4, 6, 8) or settings.get("rake_quick")
    ):
        k = 4
    if type(k) is not int or k not in (2, 3, 4, 6, 8):
        return
    if (
        owner.num_spec_tokens not in LOOKUP
        or owner.dynamic_sd_lookup != LOOKUP[owner.num_spec_tokens]
        or batch.num_spec_tokens_to_schedule != owner.num_spec_tokens
    ):
        raise RuntimeError("Unexpected dynamic schedule.")
    if k in LOOKUP[owner.num_spec_tokens]:
        batch.num_spec_tokens_to_schedule = k


def register():
    if version("vllm") != "0.36.0":
        raise RuntimeError("This experiment requires vLLM 0.36.0.")
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._update_after_schedule
    if getattr(original, "_rake_window", False):
        return
    if list(signature(original).parameters) != ["self", "scheduler_output"]:
        raise RuntimeError("Unknown scheduler update interface.")

    @wraps(original)
    def update(self, scheduler_output):
        # AsyncScheduler builds its next-step placeholders after this method.
        # Leave the current step's token counts untouched.
        select(self, scheduler_output)
        return original(self, scheduler_output)

    update._rake_window = True
    Scheduler._update_after_schedule = update
