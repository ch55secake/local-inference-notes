"""Recompute full versus compact draft-head contrasts with the original target."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("vocabulary", "sampling")]
import followup
import prepare
from assess import repeated
from prepare import parallel, writing
from writing import analyse, proof

DATA = HERE / "data"
SHEETS = ("summary", "paired", "cohorts", "gpu", "rounds")


def projection(row, arm, k, ids):
    calls = row["projection_calls"]
    assert row["arm"] == arm and row["k"] == k
    assert len(calls) == 2 and all(type(x) is int and x >= 0 for x in calls)
    assert calls[int(arm != "full")] > 0 and calls[int(arm == "full")] == 0
    if arm == "full":
        assert not row["inserted"]
        allowed = range(proof.bank.TAIL)
        return proof.audit(row, allowed)
    return followup.neural(row, ids)


def load(folder=DATA):
    items = prepare.deck()
    _, new, refs = writing.load()
    ids = proof.inputs(list(prepare.stage.prompts())) | new
    meta = json.loads((folder / "experiment.json").read_text())
    assert (
        meta["serial"]
        and meta["verifier"] == "block"
        and meta["draft_temperature_scale"] == 0.8
    )
    assert meta["groups"] == list(parallel.GROUPS) and meta["repeats"] == 2
    assert (
        meta["drafter"] == parallel.fetch.REPO
        and meta["revision"] == parallel.fetch.REVISION
    )
    head = meta["output"]
    assert (
        head["tied"]
        and head["shape"] == [248320, 2560]
        and head["bytes"] == 248320 * 2560 * 2
    )
    assert head["dtype"] in ("torch.float16", "torch.bfloat16")
    k = meta["width"]
    assert meta["kv_mib"] == parallel.BUDGETS[k]
    primes = analyse.read(folder / "prime.jsonl")
    rows = analyse.read(folder / "result.jsonl")
    assert len(primes) == 6 and len(rows) == 408
    followup.ordered(primes + rows, 0)
    for start, group in [(0, "functions"), (3, "checks")]:
        item = next(i for i in items if i["group"] == group)
        for row, arm in zip(
            primes[start : start + 3], ("full", "output", "output+input"), strict=True
        ):
            analyse.validate(row, dict(item, case="prime-" + group, cap=48))
            projection(row, arm, k, ids[item["case"]])
    checks = []
    sequence = (
        (item, rep, ordinal, arm)
        for item, order, rep in parallel.plan(items)
        for ordinal, arm in enumerate(order)
    )
    for row, (item, rep, ordinal, arm) in zip(rows, sequence, strict=True):
        inp = ids[item["case"]]
        followup.check(row, item, inp, refs, rep, ordinal, arm)
        check = projection(row, arm, k, inp)
        row["repetition"] = repeated(row["reply"])
        checks.append(
            {
                "number": row["number"],
                "case": row["case"],
                "rep": rep,
                "arm": arm,
                "calls": sum(row["projection_calls"]),
                **check,
            }
        )
    return rows, checks


def run(out, folder):
    rows, checks = load(folder)
    totals = []
    matches = []
    subsets = []
    for tag, arms in followup.groups(rows).items():
        other = "output+input" if tag == "new-edits" else "output"
        for arm in ("full", other):
            records = arms[arm]
            spans = sum(r["repetition"]["windows"] for r in records.values())
            duplicates = sum(r["repetition"]["duplicates"] for r in records.values())
            totals.append(
                {
                    "group": tag,
                    "arm": arm,
                    **followup.summary(records),
                    "repeated_pct": 100 * duplicates / spans if spans else 0,
                    "worst_repeat_pct": max(
                        r["repetition"]["repeat_pct"] for r in records.values()
                    ),
                }
            )
        body, parts = followup.paired(arms["full"], arms[other])
        labels = {"group": tag, "control": "full", "test": other}
        matches.append({**labels, **body})
        for name, part in parts:
            subsets.append({**labels, "subset": name, **part})
    for name, table in zip(
        SHEETS,
        [totals, matches, subsets, [followup.telemetry(rows, folder)], checks],
        strict=True,
    ):
        analyse.write(out / (name + ".csv"), table)
    print(len(rows), "verified parallel draft requests,", len(matches), "comparisons")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    run(args.out, args.data)
