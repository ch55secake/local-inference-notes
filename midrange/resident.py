"""Refresh up to two earlier full paths if their block budgets fit.

The estimate only controls recency. vLLM remains responsible for admission,
exact prefix matching, reference counts and the materialization of pages.
"""


def budget(files, tokens, page):
    # Allow another page and three groups of three recurrent pages for
    # temporary state, plus a shared null block. Paths can share blocks.
    transient = 1 + 3 * 3 + 1
    active = (tokens + page - 1) // page
    saved = sum(len(groups) for entry in files for _, groups in entry.full)
    return saved + active + transient


def promote_two(pool, request, path, stride, promote):
    from .revisits import TRACE, identify

    flags = getattr(request.sampling_params, "extra_args", None) or {}
    files = getattr(pool, "_rake_files", [])
    key = identify(request, stride)
    if (
        flags.get("rake_keep_two", True) is not True
        or not files
        or files[0].full is not path
        or key is None
        or files[0].key == key
    ):
        return promote(pool, path)
    older = [f for f in files if f.key != key][:2]
    if len(older) == 2:
        needed = budget(older, request.num_prompt_tokens, stride * pool.hash_block_size)
        if needed <= pool.num_gpu_blocks:
            moved = promote(pool, older[1].full)
            if TRACE:
                print(
                    "Prior paths both", needed, pool.num_gpu_blocks, moved, flush=True
                )
        elif TRACE:
            print("Prior paths short", needed, pool.num_gpu_blocks, 0, flush=True)
    # Promote the most recent file last even after a miss on the older path.
    return promote(pool, path)
