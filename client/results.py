"""Compare command launch and request costs by prompt, combining the two orders."""

import argparse
import csv
import hashlib
import json
from itertools import pairwise
from math import ceil
from pathlib import Path
from random import Random
from statistics import median

import measure
import prepare

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TIMES = ("first_ms", "visible_ms", "reported_visible_ms", "wall_ms", "cpu_ms")
SEED = 678132


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def exact(row, task):
    if row["finish"] != "stop":
        return False
    reference = task["expected"]
    if isinstance(reference, dict):
        try:
            return json.loads(row["reply"]) == reference
        except json.JSONDecodeError:
            return False
    return row["reply"].strip() == reference


def load(folder):
    tasks = prepare.deck()
    prime = read(folder / "prime.jsonl")
    rows = read(folder / "result.jsonl")
    planned = [(measure.PRIME, c, -1, i) for i, c in enumerate(measure.CLIENTS)] + list(
        measure.plan(tasks)
    )
    assert len(prime) == 2 and len(rows) == 120
    for row, (task, client, rep, index) in zip(prime + rows, planned, strict=True):
        assert (row["case"], row["client"], row["rep"], row["ordinal"]) == (
            task["case"],
            client,
            rep,
            index,
        )
        assert (
            row["prompt_sha256"] == hashlib.sha256(task["prompt"].encode()).hexdigest()
        )
        assert row["seed"] == task["seed"] and task["temperature"] == 0.7
        assert 0 < row["tokens"] <= row["limit"] == task["limit"]
        assert row["reply"].strip() and row["finish"] in ("stop", "length")
        assert 0 < row["first_ms"] <= row["visible_ms"] <= row["wall_ms"]
        assert (
            0
            < row["reported_visible_ms"]
            <= row["reported_total_ms"]
            <= row["wall_ms"] + 0.5
        )
        assert row["reported_visible_ms"] <= row["visible_ms"] + 0.5
        assert row["major"] >= 0 and row["cpu_ms"] > 0
        c = row["counts"]
        assert c["request_prefill_time_seconds_count"] == 1
        assert c["request_prefill_time_seconds_sum"] >= 0
        assert c["draft_tokens"] == 4 * c["drafts"]
        assert c["accepted_tokens"] <= c["verified_tokens"] == c["draft_tokens"]
        if rep >= 0:
            row["exact"] = exact(row, task)
    assert all(
        x["epoch"] + x["wall_ms"] / 1000 <= y["epoch"] + 0.001
        for x, y in pairwise(prime + rows)
    )
    return prime, rows


def quantile(values, p):
    return sorted(values)[ceil(len(values) * p) - 1]


def summary(rows):
    return {
        "requests": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "natural_stops": sum(r["finish"] == "stop" for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        **{k: median(r[k] for r in rows) for k in TIMES},
        "visible_p95_ms": quantile([r["visible_ms"] for r in rows], 0.95),
        "visible_max_ms": max(r["visible_ms"] for r in rows),
        "prefill_ms": median(
            r["counts"]["request_prefill_time_seconds_sum"] * 1000 for r in rows
        ),
        "total_s": sum(r["wall_ms"] for r in rows) / 1000,
        "major_client": sum(r["major"] for r in rows),
        "major_server": sum(
            r["proc"][s + "_majflt"] for r in rows for s in ("api", "engine")
        ),
    }


def match(rows):
    cases = {}
    for r in rows:
        group = cases.setdefault((r["case"], r["rep"]), {})
        assert r["client"] not in group
        group[r["client"]] = r
    pairs = [(g["python"], g["go"]) for g in cases.values()]
    for a, b in pairs:
        assert a["seed"] == b["seed"] and a["prompt_sha256"] == b["prompt_sha256"]
        assert a["ordinal"] + b["ordinal"] == 1
    return pairs


def estimate(pairs, key):
    xs, ys = zip(*[(x[key], y[key]) for x, y in pairs], strict=True)
    diffs = [x - y for x, y in zip(xs, ys, strict=True)]
    return {
        "field": key,
        "pairs": len(xs),
        "go_sooner": sum(d > 0 for d in diffs),
        "python_ms": median(xs),
        "go_ms": median(ys),
        "diff_medians_ms": median(xs) - median(ys),
        "paired_diff_ms": median(diffs),
    }


def bounds(pairs, key, rounds=10000):
    groups = {}
    for a, b in pairs:
        groups.setdefault(a["case"], []).append((a[key], b[key]))
    assert all(len(g) == 2 for g in groups.values())
    pool = list(groups.values())
    rng = Random(SEED)
    diffs = []
    for _ in range(rounds):
        selection = rng.choices(pool, k=len(pool))
        xs, ys = zip(*(pair for group in selection for pair in group), strict=True)
        diffs.append(median(xs) - median(ys))
    return {"low_ms": quantile(diffs, 0.025), "high_ms": quantile(diffs, 0.975)}


def same(a, b):
    return all(a[k] == b[k] for k in ("reply", "tokens", "finish"))


def tables(rows):
    stats = []
    deltas = []
    pairs = match(rows)
    for scope, selected in [
        ("all", pairs),
        ("python-first", [(a, b) for a, b in pairs if a["ordinal"] == 0]),
        ("go-first", [(a, b) for a, b in pairs if b["ordinal"] == 0]),
        ("pass-1", [(a, b) for a, b in pairs if a["rep"] == 0]),
        ("pass-2", [(a, b) for a, b in pairs if a["rep"] == 1]),
    ]:
        for side in zip(*selected, strict=True):
            stats.append({"scope": scope, "client": side[0]["client"], **summary(side)})
        for name in TIMES:
            interval = (
                bounds(selected, name)
                if scope == "all"
                else dict.fromkeys(("low_ms", "high_ms"), "")
            )
            deltas.append(
                {
                    "scope": scope,
                    **estimate(selected, name),
                    **interval,
                    "identical": sum(same(x, y) for x, y in selected),
                }
            )
    return stats, deltas


def run(folder, out):
    prime, rows = load(folder)
    summary_rows, paired = tables(rows)
    for name, table in (("summary", summary_rows), ("paired", paired)):
        with (out / (name + ".csv")).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(table[0]))
            writer.writeheader()
            for row in table:
                writer.writerow(
                    {
                        k: round(v, 5) if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
    print(len(rows), "command launches and", len(prime), "primers validated.")
    print(next(r for r in paired if r["field"] == "visible_ms"))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    run(args.data, args.out)
