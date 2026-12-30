"""Account for elapsed time using captured block boundaries, in paired requests.

These summaries are descriptive. They cannot identify the time spent inside
individual GPU kernels. This analysis was added after seeing the first timings.
"""

import argparse
from itertools import combinations
from math import isclose
from pathlib import Path

import deck
import followup
import head_results
import results
from deck import analyse

HERE = Path(__file__).resolve().parent


def cost(batch):
    _, wall, _, stream = analyse.pooled(batch)
    first = sum(r["first_token_ms"] for r in batch)
    tail = sum(r["e2e_ms"] - r["chunks"][-1][0] for r in batch)
    n = sum(len(r["chunks"]) - 1 for r in batch)
    assert n > 0 and all(r["chunks"][0][1] == 1 for r in batch)
    assert isclose(first + stream + tail, wall)
    return wall, first, tail, n, stream / n


def split(a, b):
    t, f, e, n, p = cost(a)
    u, g, h, m, q = cost(b)
    count = (n - m) * (p + q) / 2
    spacing = (p - q) * (n + m) / 2
    assert isclose(t - u, f - g + e - h + count + spacing, abs_tol=1e-6)
    return {
        "pairs": len(a),
        "identical_ids": sum(x["ids"] == y["ids"] for x, y in zip(a, b, strict=True)),
        "a_s": t / 1000,
        "b_s": u / 1000,
        "saved_s": (t - u) / 1000,
        "a_rounds": n,
        "b_rounds": m,
        "a_ms_per_round": p,
        "b_ms_per_round": q,
        "first_s": (f - g) / 1000,
        "round_count_s": count / 1000,
        "round_spacing_s": spacing / 1000,
        "tail_s": (e - h) / 1000,
    }


def describe(rows, settings):
    arms = followup.groups(rows)["unseen"]
    tasks = {row["case"]: row["kind"] for row, _ in deck.tasks()}
    for left, right in combinations(settings, 2):
        a = arms[left]
        b = arms[right]
        assert a.keys() == b.keys() and len(a) == 48
        fields = {"control": left, "test": right}
        for subset in ["all", "literal", "rename", "insert", "delete", "no-major"]:
            keys = list(a)
            if subset == "no-major":
                keys = [
                    k
                    for k in keys
                    if not any(followup.cohorts.faults(r) for r in (a[k], b[k]))
                ]
            elif subset != "all":
                keys = [k for k in keys if tasks[k[0]] == subset]
                assert len(keys) == 12
            if keys:
                body = split([a[k] for k in keys], [b[k] for k in keys])
                yield {**fields, "subset": subset, **body}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--original", action="store_true")
    args = p.parse_args()
    if args.original:
        rows, _, arms = head_results.load()
        prefix = "head_"
    else:
        rows, _ = results.load()
        arms = results.trial.ARMS
        prefix = ""
    data = list(describe(rows, arms))
    analyse.write(args.out / (prefix + "factors.csv"), data)
    print(len(data), "paired timing decompositions")


if __name__ == "__main__":
    main()
