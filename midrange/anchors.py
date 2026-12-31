"""Refresh existing whole-page checkpoints behind the two cached file ends.

Use only the saved path and the free budget remaining after its estimate.
The new request's edit position and subsequent file order are unknown.
"""


def refresh(pool, older, needed, promote, trace):
    # Up to four earlier states per path. Each requires three recurrent
    # blocks. Their attention pages are already in the complete path.
    if len(older) != 2 or needed < 0:
        raise ValueError("Expected two paths and a nonnegative budget")
    limit = min(4, max(0, pool.num_gpu_blocks - needed) // 6)
    totals = []
    for entry in reversed(older):
        last, groups = entry.full[-1]
        count = 0
        for key, ids in reversed(entry.full):
            if count == limit or len(groups) != 3:
                break
            if len(ids) != 1 or key == last:
                continue
            if not pool.get_cached_block(key, groups):
                continue
            if promote(pool, [(key, groups)]):
                count += 1
        totals.append(count)
    if trace:
        print("Prior paths extra", limit, *totals, flush=True)
    return totals
