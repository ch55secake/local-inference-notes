"""Request a checkpoint before a disappearing marker on eligible follow-ups.

Only adjust the write hint. vLLM chooses the cache hit and validates every key.
"""

UNIT = 64
MARKER = (248068, 271, 248069, 271)


def extra_boundary(request, args, lookahead):
    if (
        "rake_suffix" in args
        or type(lookahead) is not int
        or lookahead != 1
        or args.get("rake_boundary", "both") != "both"
        or not all(
            type(args.get(k)) is int and args[k] == 1
            for k in ("rake_keep_file", "rake_turn_tail")
        )
    ):
        return 0
    n = request.num_prompt_tokens
    suffix = len(MARKER) + lookahead
    if not (16384 <= n <= 73728 and 0 < n % UNIT < suffix):
        return 0
    ids = getattr(request, "prompt_token_ids", None)
    if ids is None or len(ids) != n or tuple(ids[-len(MARKER) :]) != MARKER:
        return 0
    return suffix
