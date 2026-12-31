"""For an opt-in edit, abandon source proposals after sustained low acceptance."""

from collections import deque

WINDOW = 12
CUTOFF = 2 * WINDOW


def choose(req, width):
    """Seven uses lookup. Six selects the ordinary MTP route on the same worker.

    The asynchronous scheduler can be one round behind. Use only committed
    token counts. A new request starts without observations, regardless of
    the previous request's slot.
    """
    settings = getattr(req.sampling_params, "extra_args", None) or {}
    if not (
        type(width) is int
        and width == 7
        and settings.get("rake_proposal") == "source"
        and not settings.get("rake_quick")
        and req.sampling_params.temperature == 0
        and 16384 <= req.num_prompt_tokens <= 67584
    ):
        return width
    saved = getattr(req, "_rake_progress", None)
    if saved is False:
        return 6
    total = req.num_output_tokens
    if saved is None:
        req._rake_progress = (total, deque(maxlen=WINDOW))
        return width
    previous, steps = saved
    advance = total - previous
    if advance < 0 or advance > 8:
        steps.clear()
    elif previous and advance:
        steps.append(advance)
    if len(steps) == WINDOW and sum(steps) <= CUTOFF:
        req._rake_progress = False
        return 6
    req._rake_progress = (total, steps)
    return width
