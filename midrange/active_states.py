"""Give priority to earlier state during a long prefill, before a file switch.

The cutoff for a previous file and the current request's token boundary are
both determined by vLLM. Only this experiment uses the extra promotions.
"""

LIMIT = 4


def allowance(pool_size, needed, others):
    """Reserve space for prior paths before refreshing a current checkpoint."""
    if others not in (1, 2) or needed < 0 or pool_size < 0:
        raise ValueError("Invalid checkpoint budget")
    return min(LIMIT, max(0, (pool_size - needed - 3 * LIMIT * others) // 3))


def refresh(states, groups, pages, cap, pool, promote, bounds):
    from .placement import select
    from .revisits import TRACE

    proposed = select(states, pages, cap)
    moved = sum(bool(promote(pool, [(states[x], groups)])) for x in proposed)
    if TRACE:
        print(
            "During prefill",
            *bounds,
            pages,
            cap,
            moved,
            ",".join(map(str, states)) or "-",
            ",".join(map(str, proposed)) or "-",
            flush=True,
        )


def prefill(pool, request, path, stride, computed, promote):
    flags = getattr(request.sampling_params, "extra_args", None) or {}
    if flags.get("rake_anchors") != "during":
        return
    from .resident import budget
    from .revisits import identify

    key = identify(request, stride)
    files = getattr(pool, "_rake_files", [])
    if not files or key is None or files[0].key == key or files[0].full is not path:
        return
    older = [f for f in files if f.key != key][:2]
    page = stride * pool.hash_block_size
    size = request.num_prompt_tokens
    pages = (size + page - 1) // page
    needed = budget(older, size, page)
    cap = allowance(pool.num_gpu_blocks, needed, len(older))
    last, groups = path[-1]
    if not cap or len(groups) != 3:
        return
    # Preserve the first completed file before a third one exists.
    # Once two files exist, the ordinary spacing rule covers both.
    if len(older) == 1:
        entry = older[0]
        saved = {
            pos: k
            for pos, (k, ids) in enumerate(path, 1)
            if pos < entry.pages
            and k != last
            and len(ids) == 1
            and pool.get_cached_block(k, groups)
        }
        refresh(
            saved,
            groups,
            entry.pages,
            LIMIT,
            pool,
            promote,
            ("previous", needed, 1, entry.pages - 1),
        )
    # Examine only boundaries already reached. A live or pending block
    # will not be moved by the underlying recency operation.
    keys = request.block_hashes
    reached = min(computed // page, len(keys) // stride, pages - 1)
    states = {
        p: keys[p * stride - 1]
        for p in range(1, reached + 1)
        if pool.get_cached_block(keys[p * stride - 1], groups)
    }
    refresh(
        states,
        groups,
        pages,
        cap,
        pool,
        promote,
        ("current", needed, len(older), reached),
    )
