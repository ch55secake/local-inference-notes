"""Shared validation and tables for serial follow-up experiments."""

import hashlib
import json
from collections import defaultdict
from itertools import pairwise
from statistics import median

import analyse
import cohorts
import device
import proof


def ordered(rows, start):
    assert [r["number"] for r in rows] == list(range(start, start + len(rows)))
    assert all(
        a["epoch"] + a["e2e_ms"] / 1000 < b["epoch"] + 0.01 for a, b in pairwise(rows)
    )


def check(r, item, prompt, answers, rep, ordinal, label, *, single=False):
    analyse.validate(r, item, single=single)
    assert r["rep"] == rep and r["ordinal"] == ordinal
    assert len(prompt) == r["input_tokens"]
    assert (
        hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
        == r["input_hash"]
    )
    assert all(len(chunk) == 2 for chunk in r["chunks"])
    r.update(setting=label, right=analyse.correct(r, answers))


def neural(r, prompt):
    allowed, number = proof.support(r["arm"], prompt, 40960)
    assert r["inserted"] == number
    return proof.audit(r, allowed)


def groups(rows):
    by_group = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["case"], row["rep"]
        group = by_group[row["group"]][row["setting"]]
        assert key not in group
        group[key] = row
    return by_group


def paired(left, right):
    pairs = cohorts.join({"a": left, "b": right}, "a", "b")
    assert all(
        r["seed"] == s["seed"] and r["input_hash"] == s["input_hash"] for r, s in pairs
    )
    a, b = zip(*pairs, strict=True)
    body = {**cohorts.describe(pairs), **analyse.matched(a, b)}
    if "outer_ms" in a[0]:
        oa, ob = (sum(r["outer_ms"] for r in side) / 1000 for side in (a, b))
        body.update(a_outer_s=oa, b_outer_s=ob, outer_saved_pct=100 * (1 - ob / oa))
    return body, [(name, cohorts.describe(obs)) for name, obs in cohorts.slices(pairs)]


def summary(rows):
    replies = list(rows.values())
    steps = sum(len(r["chunks"]) - 1 for r in replies)
    return {
        "prompts": len({r["case"] for r in replies}),
        **analyse.summary(replies),
        "tokens_after_first_per_step": sum(r["generated"] - 1 for r in replies) / steps,
        "median_step_ms": median(
            b[0] - a[0] for r in replies for a, b in pairwise(r["chunks"])
        ),
        "p95_step_ms": analyse.q(
            [b[0] - a[0] for r in replies for a, b in pairwise(r["chunks"])], 0.95
        ),
        "memory_pressure_s": sum(r["proc"]["memory_us"] for r in replies) / 1e6,
    }


def telemetry(rows, folder):
    path = folder / "samples.gpu"
    start = rows[0]["epoch"]
    stop = rows[-1]["epoch"] + rows[-1]["e2e_ms"] / 1000
    body = list(device.samples(path))
    assert body[0][0] <= start and body[-1][0] >= stop - 2
    active = [p for p in body if start <= p[0] <= stop]
    ts, t, w, u, m, f, hot = zip(*active, strict=True)
    return {
        "requests": len(rows),
        "cases": len({r["case"] for r in rows}),
        "window_s": stop - start,
        "samples": len(ts),
        "largest_gap_s": max(b - a for a, b in pairwise(ts)),
        "initial_mib": body[0][4],
        "peak_mib": max(m),
        "added_mib": max(m) - body[0][4],
        "median_c": median(t),
        "max_c": max(t),
        "median_w": median(w),
        "max_w": max(w),
        "median_util_pct": median(u),
        "median_mhz": median(f),
        "thermal_slowdown": sum(hot),
    }
