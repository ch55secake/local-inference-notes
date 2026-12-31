"""Rank currently reachable recurrent states for a uniformly placed edit."""


def select(points, end, limit):
    """Minimize the sum of squared gaps, using page numbers as positions.

    A uniformly located edit in a gap of length d replays d/2 pages on
    average. Both 0 and the rounded file length are fixed endpoints. Pick
    at most limit strictly interior states, breaking ties by earlier pages.
    """
    if limit < 0 or end <= 0 or any(not 0 < x < end for x in points):
        raise ValueError("Invalid page budget")
    points = sorted(set(points))
    if len(points) <= limit:
        return tuple(points)
    # Minimum cost of reaching a candidate with a given number of states.
    previous = {0: (0, ())}
    for i in range(limit):
        current = {}
        for x in points[i:]:
            current[x] = min(
                (cost + (x - y) ** 2, path + (x,))
                for y, (cost, path) in previous.items()
                if y < x
            )
        previous = current
    _, best = min((cost + (end - y) ** 2, path) for y, (cost, path) in previous.items())
    return best


def refresh(pool, older, needed, promote, trace):
    """Work within exactly the same extra-block budget as the tail policy."""
    if len(older) != 2 or needed < 0:
        raise ValueError("Expected two paths and a nonnegative budget")
    limit = min(4, max(0, pool.num_gpu_blocks - needed) // 6)
    totals = []
    for entry in reversed(older):
        last, groups = entry.full[-1]
        # The single-endpoint profile keeps full attention pages in order,
        # then one final partial or full page. Its key is excluded here.
        valid = {}
        if limit and len(groups) == 3:
            for pos, (key, ids) in enumerate(entry.full, 1):
                if pos >= entry.pages or key == last or len(ids) != 1:
                    continue
                if pool.get_cached_block(key, groups):
                    valid[pos] = key
        chosen = select(valid, entry.pages, limit)
        count = sum(bool(promote(pool, [(valid[p], groups)])) for p in chosen)
        totals.append(count)
        if trace:
            print(
                "Placement",
                entry.pages,
                limit,
                count,
                ",".join(map(str, valid)) or "-",
                ",".join(map(str, chosen)) or "-",
                flush=True,
            )
    if trace:
        print("Prior paths extra", limit, *totals, flush=True)
    return totals
