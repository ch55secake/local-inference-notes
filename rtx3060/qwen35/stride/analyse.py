"""Validate single-stream traces and report paired comparisons by prompt."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import pairwise
from math import ceil, isclose
from pathlib import Path
from random import Random
from statistics import median

HERE = Path(__file__).resolve().parent


def validate(r):
    k = r["k"] or 4
    c = r["counts"]
    slots = c["drafts"]
    n = r["generated"]
    if k not in (-1, 2, 3, 4, 6, 8) or not r["isolated"] or r["quick"] or r["cached"]:
        raise ValueError("Expected a single verified, uncached stream")
    if (
        c["request_prefill_time_seconds_count"] != 1
        or (k != -1 and c["draft_tokens"] != slots * k)
        or c["verified_tokens"] != c["draft_tokens"]
    ):
        raise ValueError("Width or request count inconsistent with counters")
    if r["params"] != ({"vllm_xargs": {"rake_steps": k}} if r["k"] else None):
        raise ValueError("Unexpected sampling override")
    if not (0 < n <= r["limit"] and r["finish"] in ("stop", "length") and r["reply"]):
        raise ValueError("Incomplete reply")
    if r["finish"] == "length" and n != r["limit"]:
        raise ValueError("Unexpected truncation")
    if not (
        r["chunks"][-1][1] == n
        and 0 < r["first_token_ms"] <= r["visible_ms"] <= r["e2e_ms"]
        and isclose(r["e2e_ms"], 1000 * (r["end"] - r["start"]), abs_tol=0.01)
    ):
        raise ValueError("Inconsistent timing")
    if any(
        t >= tt or u >= uu for (t, u), (tt, uu) in zip(r["chunks"], r["chunks"][1:])
    ):
        raise ValueError("Out-of-order stream")
    verified = [c.get(f"verified_tokens_per_pos_{i}", 0) for i in range(8)]
    if k == -1 and (
        verified[0] != slots
        or any(a < b for a, b in pairwise(verified))
        or verified[::2] != verified[1::2]
        or sum(verified) != c["verified_tokens"]
    ):
        raise ValueError("Unexpected adaptive draft histogram")
    accepted = [c.get(f"accepted_tokens_per_pos_{i}", 0) for i in range(8)]
    if (
        sum(accepted) != c["accepted_tokens"]
        or (k != -1 and any(accepted[k:]))
        or any(a > b for a, b in zip(accepted, verified, strict=True))
        or any(a < b for a, b in zip([slots] + accepted, accepted))
    ):
        raise ValueError("Inconsistent acceptance")
    if "correct" in r:
        answer = r["reply"].strip()
        if isinstance(r["expected"], dict):
            try:
                answer = json.loads(answer)
            except ValueError:
                answer = None
        if r["correct"] != (answer == r["expected"] and r["finish"] == "stop"):
            raise ValueError("Answer score inconsistent")
    return r


def group_pairs(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = (r["suite"], r["case"], r["rep"], r["temperature"])
        pair = groups[key]
        if r["k"] in pair:
            raise ValueError("Duplicate arm")
        if pair:
            old = next(iter(pair.values()))
            for field in ("prompt", "seed", "input_tokens", "limit", "expected"):
                if old[field] != r[field]:
                    raise ValueError("Mismatched condition " + field)
        pair[r["k"]] = r
    widths = {tuple(sorted(p)) for p in groups.values()}
    if len(widths) != 1:
        raise ValueError("Missing or inconsistent arm")
    return list(groups.values())


def percentile(values, p):
    # Empirical nearest-rank quantile. Always return an observed value.
    a = sorted(values)
    if not a:
        return None
    return a[ceil(p * len(a)) - 1]


def aggregate(r):
    n = sum(x["generated"] for x in r)
    seconds = sum(x["e2e_ms"] for x in r) / 1000
    stream_n = sum(x["chunks"][-1][1] - x["chunks"][0][1] for x in r)
    stream_s = sum(x["chunks"][-1][0] - x["chunks"][0][0] for x in r) / 1000
    steps = sum(x["counts"]["drafts"] for x in r)
    accepted = sum(x["counts"]["accepted_tokens"] for x in r)
    latency = [x["visible_ms"] for x in r]
    gaps = [b - a for x in r for a, b in pairwise(x["visible_chunks_ms"])]
    after_64 = [
        next(t for t, n in x["chunks"] if n >= 64) for x in r if x["generated"] >= 64
    ]
    tokens_per_step = 1 + accepted / steps if steps else None
    step_ms = (
        sum(x["e2e_ms"] - x["first_token_ms"] for x in r) / steps if steps else None
    )
    return {
        "requests": len(r),
        "stopped": sum(x["finish"] == "stop" for x in r),
        "tokens": n,
        "seconds": seconds,
        "tps": n / seconds,
        "stream_tps": stream_n / stream_s if stream_s else None,
        "median_ttft_ms": median(x["visible_ms"] for x in r),
        "median_first_token_ms": median(x["first_token_ms"] for x in r),
        "median_prefill_ms": 1000
        * median(x["counts"]["request_prefill_time_seconds_sum"] for x in r),
        "median_queue_ms": 1000
        * median(x["counts"]["request_queue_time_seconds_sum"] for x in r),
        "max_ttft_ms": max(x["visible_ms"] for x in r),
        "median_ms": median(x["e2e_ms"] for x in r),
        "median_step_ms": median(
            (x["e2e_ms"] - x["first_token_ms"]) / x["counts"]["drafts"]
            for x in r
            if x["counts"]["drafts"]
        )
        if steps
        else None,
        "cpu_stall_s": sum(x["proc"]["cpu_stall_us"] for x in r) / 1e6,
        "mem_stall_s": sum(x["proc"]["memory_stall_us"] for x in r) / 1e6,
        "passed_per_min": 60 * sum(x["correct"] for x in r) / seconds
        if all("correct" in x for x in r)
        else None,
        "p95_first_text_ms": percentile(latency, 0.95),
        "reached_64": len(after_64),
        "median_64_ms": median(after_64) if after_64 else None,
        "median_gap_ms": median(gaps) if gaps else None,
        "p95_gap_ms": percentile(gaps, 0.95),
        "pause_count_100": sum(t > 100 for t in gaps),
        "max_gap_ms": max(x["max_gap_ms"] for x in r),
        "gaps_100": sum(x["max_gap_ms"] > 100 for x in r),
        "proc_io_seconds": sum(x["proc"]["io_stall_us"] for x in r) / 1e6,
        "engine_faults": sum(x["proc"]["engine_majflt"] for x in r),
        "steps": steps,
        "accepted_1": sum(x["counts"].get("accepted_tokens_per_pos_0", 0) for x in r),
        "accepted_2": sum(x["counts"].get("accepted_tokens_per_pos_1", 0) for x in r),
        "accepted_3": sum(x["counts"].get("accepted_tokens_per_pos_2", 0) for x in r),
        "accepted_4": sum(x["counts"].get("accepted_tokens_per_pos_3", 0) for x in r),
        **{
            f"accepted_{i + 1}": sum(
                x["counts"].get(f"accepted_tokens_per_pos_{i}", 0) for x in r
            )
            for i in range(4, 8)
        },
        **{
            f"steps_{k}": sum(
                x["counts"].get(f"verified_tokens_per_pos_{k - 1}", 0)
                - x["counts"].get(f"verified_tokens_per_pos_{k}", 0)
                for x in r
            )
            for k in (2, 3, 4, 6, 8)
        },
        "mean_drafts": sum(x["counts"]["draft_tokens"] for x in r) / steps
        if steps
        else None,
        "tokens_per_step": tokens_per_step,
        "step_ms": step_ms,
        "p1": sum(x["counts"].get("accepted_tokens_per_pos_0", 0) for x in r) / steps
        if steps
        else None,
        "plast": sum(
            x["counts"].get("accepted_tokens_per_pos_" + str((x["k"] or 4) - 1), 0)
            for x in r
        )
        / steps
        if steps and all(x["k"] != -1 for x in r)
        else None,
        "worst_dup12": max(x["dup12"] for x in r),
        "passed": sum(x["correct"] for x in r)
        if all("correct" in x for x in r)
        else None,
    }


def paired_gain(a, b, draws=5000):
    # Resample prompts, keeping all repetitions of the same prompt together.
    grouped = defaultdict(lambda: [0, 0, 0, 0])
    for x, y in zip(a, b, strict=True):
        if x["case"] != y["case"] or x["rep"] != y["rep"]:
            raise ValueError("Order mismatch")
        v = grouped[x["case"]]
        v[0] += x["generated"]
        v[1] += x["e2e_ms"]
        v[2] += y["generated"]
        v[3] += y["e2e_ms"]

    def gain(blocks):
        ta, sa, tb, sb = map(sum, zip(*blocks))
        return 100 * (tb * sa / (ta * sb) - 1)

    v = list(grouped.values())
    obs = gain(v)
    if len(v) < 4:
        return obs, None, None
    rng = Random(2425)
    g = sorted(gain(rng.choices(v, k=len(v))) for _ in range(draws))
    return obs, g[int(draws * 0.025)], g[int(draws * 0.975)]


def compare(group, arm, base):
    a = [p[base] for p in group]
    b = [
        p[arm] if arm != "rule" else p[3 if p[base]["case"].startswith("story-") else 4]
        for p in group
    ]
    pct, lo, hi = paired_gain(a, b)
    same = [
        (x, y)
        for x, y in zip(a, b)
        if x["reply"] == y["reply"]
        and x["finish"] == y["finish"]
        and x["generated"] == y["generated"]
    ]
    return dict(
        baseline=base,
        arm=arm,
        **aggregate(b),
        pct_tps=pct,
        boot_lo=lo,
        boot_hi=hi,
        time_saved_pct=100
        * (1 - sum(x["e2e_ms"] for x in b) / sum(x["e2e_ms"] for x in a)),
        sooner=sum(x["e2e_ms"] > y["e2e_ms"] for x, y in zip(a, b)),
        higher_tps=sum(
            x["generated"] * y["e2e_ms"] < y["generated"] * x["e2e_ms"]
            for x, y in zip(a, b, strict=True)
        ),
        same_sooner=sum(x["e2e_ms"] > y["e2e_ms"] for x, y in same),
        same=len(same),
        same_base_s=sum(x["e2e_ms"] for x, y in same) / 1000,
        same_arm_s=sum(y["e2e_ms"] for x, y in same) / 1000,
    )


def summarise(name, rows):
    pairs = group_pairs(rows)
    widths = sorted(pairs[0], key=lambda k: (k != 4, -k))
    base = 4 if 4 in widths else widths[0]
    subsets = {"all": pairs}
    if pairs[0][base]["suite"] in ("contrast", "fresh"):
        for kind in ["code", "story"]:
            subsets[kind] = [p for p in pairs if p[base]["case"].startswith(kind + "-")]
    for key, group in subsets.items():
        if not group:
            continue
        arms = list(widths)
        if key == "all" and len(subsets) > 1 and {3, 4} <= set(widths):
            arms.append("rule")
        for k in arms:
            yield dict(run=name, group=key, **compare(group, k, base))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: round(v, 5) if type(v) == float else v for k, v in r.items()}
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="*")
    args = ap.parse_args()
    summary = []
    per = []
    for path in args.files or sorted((HERE / "data").glob("*.jsonl")):
        rows = [validate(json.loads(l)) for l in path.read_text().splitlines()]
        if any(r["end"] > s["start"] for r, s in pairwise(rows)):
            raise ValueError("Overlap in " + str(path))
        for r in rows:
            detail = {
                k: r[k]
                for k in (
                    "case",
                    "rep",
                    "k",
                    "ordinal",
                    "temperature",
                    "seed",
                    "input_tokens",
                    "generated",
                    "finish",
                    "e2e_ms",
                    "first_token_ms",
                    "visible_ms",
                    "max_gap_ms",
                    "dup12",
                )
            }
            per.append(
                dict(
                    run=path.stem,
                    **detail,
                    step_count=r["counts"]["drafts"],
                    accepted=r["counts"]["accepted_tokens"],
                    io_stall_ms=r["proc"]["io_stall_us"] / 1000,
                    cpu_stall_ms=r["proc"]["cpu_stall_us"] / 1000,
                    correct=r.get("correct"),
                )
            )
        for row in summarise(path.stem, rows):
            summary.append(row)
            print(
                path.stem,
                row["group"],
                row["arm"],
                round(row["tps"], 1),
                "tok/s",
                round(row["pct_tps"], 2),
                "%",
                "sooner",
                row["sooner"],
                "same",
                row["same"],
                "of",
                row["requests"],
                "step",
                round(row["step_ms"] or 0, 3),
            )
    if summary:
        write(HERE / "summary.csv", summary)
        write(HERE / "measurements.csv", per)


if __name__ == "__main__":
    main()
