"""Audit the four-client experiment, with intervals clustered by message."""

import argparse
import csv
import hashlib
import json
from itertools import combinations, pairwise
from pathlib import Path
from random import Random
from statistics import median

import measure
import prepare
import results
import reuse

HERE = Path(__file__).resolve().parent
DATA = HERE / "open"
ORDER = ("python", "go", "python-open", "go-open")


def load(folder):
    prompts = prepare.messages()
    prime = results.read(folder / "prime.jsonl")
    rows = results.read(folder / "result.jsonl")
    startup = json.loads((folder / "startup.json").read_text())
    assert set(startup) == set(ORDER[2:]) and min(startup.values()) > 0
    assert len(prime) == 4 and len(rows) == 112
    planned = [
        (-1, i, measure.PRIME["prompt"], name)
        for i, name in enumerate(("go", "python", "go-open", "python-open"))
    ] + list(reuse.plan(prompts))
    records = {name: {} for name in ORDER}
    for r, (case, ordinal, prompt, name) in zip(prime + rows, planned, strict=True):
        assert (r["case"], r["ordinal"], r["client"]) == (case, ordinal, name)
        assert r["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        assert 0 < r["first_ms"] <= r["visible_ms"] <= r["wall_ms"]
        assert (
            0 < r["reported_visible_ms"] <= r["reported_total_ms"] <= r["wall_ms"] + 0.5
        )
        assert r["reported_visible_ms"] <= r["visible_ms"] + 0.5
        assert 1 <= r["tokens"] <= 1536 and r["finish"] in ("stop", "length")
        assert r["reply"].strip()
        c = r["counts"]
        assert c["request_prefill_time_seconds_count"] == 1
        assert c["request_prefill_time_seconds_sum"] >= 0
        assert c["draft_tokens"] == 4 * c["drafts"]
        assert c["accepted_tokens"] <= c["verified_tokens"] == c["draft_tokens"]
        if case >= 0:
            assert case not in records[name]
            records[name][case] = r
    assert all(
        x["epoch"] + x["wall_ms"] / 1000 <= y["epoch"] + 0.001
        for x, y in pairwise(prime + rows)
    )
    for mapping in records.values():
        assert len(mapping) == len(prompts)
        assert [sum(x["ordinal"] == i for x in mapping.values()) for i in range(4)] == [
            7
        ] * 4
    return records


def totals(key, table):
    rows = list(table.values())
    ms = [r["visible_ms"] for r in rows]
    return {
        "client": key,
        "prompts": len(rows),
        "first_ms": median(r["first_ms"] for r in rows),
        "visible_ms": median(ms),
        "p95_ms": results.quantile(ms, 0.95),
        "max_ms": max(ms),
        "reported_visible_ms": median(r["reported_visible_ms"] for r in rows),
        "prefill_ms": median(
            1000 * r["counts"]["request_prefill_time_seconds_sum"] for r in rows
        ),
        "median_wall_ms": median(r["wall_ms"] for r in rows),
        "total_s": sum(r["wall_ms"] for r in rows) / 1000,
        "tokens": sum(r["tokens"] for r in rows),
        "stopped": sum(r["finish"] == "stop" for r in rows),
        "server_major": sum(
            r["proc"][k + "_majflt"] for r in rows for k in ("api", "engine")
        ),
    }


def contrast(a, b, key, rounds=10000):
    pairs = [(a[i], b[i]) for i in sorted(a)]
    values = [(x[key], y[key]) for x, y in pairs]
    rng = Random(results.SEED)
    delta = []
    for _ in range(rounds):
        before, after = zip(*rng.choices(values, k=len(values)), strict=True)
        delta.append(median(before) - median(after))
    desc = results.estimate(pairs, key)
    return {
        "field": key,
        "median_saving_ms": desc["diff_medians_ms"],
        "median_paired_ms": desc["paired_diff_ms"],
        "low_ms": results.quantile(delta, 0.025),
        "high_ms": results.quantile(delta, 0.975),
        "test_sooner": desc["go_sooner"],
        "identical": sum(results.same(x, y) for x, y in pairs),
        "total_saved_pct": 100
        * (1 - sum(y for _, y in values) / sum(x for x, _ in values)),
    }


def run(folder, out):
    records = load(folder)
    summary = [totals(key, table) for key, table in records.items()]
    matches = []
    for left, right in combinations(ORDER, 2):
        for field in ("visible_ms", "wall_ms"):
            matches.append(
                {
                    "control": left,
                    "test": right,
                    **contrast(records[left], records[right], field),
                }
            )
    cases = []
    for i, prompt in enumerate(prepare.messages()):
        items = [records[key][i] for key in ORDER]
        cases.append(
            {
                "number": i + 1,
                "prompt": prompt,
                "unique_replies": len(
                    {(r["reply"], r["tokens"], r["finish"]) for r in items}
                ),
                **{
                    f"{key}_{metric}": records[key][i][metric]
                    for metric in ("visible_ms", "wall_ms", "tokens")
                    for key in ORDER
                },
            }
        )
    for name, table in (
        ("open_summary", summary),
        ("open_pairs", matches),
        ("open_cases", cases),
    ):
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
    print(
        "Validated 112 commands and 4 primers.",
        sum(row["unique_replies"] == 1 for row in cases),
        "prompts had identical answers in all four conditions.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    run(args.data, args.out)
