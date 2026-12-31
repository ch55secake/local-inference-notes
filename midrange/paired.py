"""Paired sensitivity analysis with each Python function kept together."""

import math
import random
from collections import defaultdict

DRAWS = 20000
SEED = 31274


def resample(a, b, *, seed, percentage=False):
    """Hold both lengths together. Return the empirical percentile interval."""
    n = len(a)
    if n != len(b) or not n:
        raise ValueError("Missing paired data")
    rng = random.Random(seed)

    def estimate(before, after):
        if percentage:
            return 100 * (1 - after / before)
        return 100 * (after - before) / (2 * n)

    values = []
    for _ in range(DRAWS):
        sampled = rng.choices(range(n), k=n)
        values.append(estimate(sum(a[i] for i in sampled), sum(b[i] for i in sampled)))
    values.sort()
    return (
        estimate(sum(a), sum(b)),
        values[math.ceil(DRAWS * 0.025) - 1],
        values[math.ceil(DRAWS * 0.975) - 1],
    )


def estimates(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["pack"] == "additional":
            grouped[row["example"]].append(row)
    if sorted(grouped) != list(range(1, 25)):
        raise ValueError("Need the entire additional set")
    for cases in grouped.values():
        if (
            {x["size"] for x in cases} != {32768, 65536}
            or len(cases) != 2
            or cases[0]["case"] != cases[1]["case"]
        ):
            raise ValueError("Pairing mismatch")
    for metric in ("name", "code", "ms"):
        saved = metric == "ms"
        ids = range(3 if saved else 1, 25)
        original, separate = (
            [sum(r[f"{tag}_{metric}"] for r in grouped[i]) for i in ids]
            for tag in ("one", "two")
        )
        observed, low, high = resample(original, separate, seed=SEED, percentage=saved)
        deltas = [
            (x - y if saved else y - x) for x, y in zip(original, separate, strict=True)
        ]
        yield {
            "quantity": "time_saved_pct"
            if saved
            else f"{metric}_gain_percentage_points",
            "functions": len(original),
            "lengths": 2,
            "gain": round(observed, 3),
            "p025": round(low, 3),
            "p975": round(high, 3),
            "improved": sum(x > 0 for x in deltas),
            "unchanged": sum(x == 0 for x in deltas),
            "regressed": sum(x < 0 for x in deltas),
            "replicates": DRAWS,
            "seed": SEED,
        }
