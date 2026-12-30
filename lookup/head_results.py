"""Verify that all unmodified-head comparisons use one tied, 16-bit output head."""

import argparse
import json
from itertools import combinations, pairwise
from pathlib import Path

import deck
import followup
import original
import policy
from deck import analyse

HERE = Path(__file__).resolve().parent
DATA = HERE / "original"
SHEETS = ("summary", "paired", "cohorts", "gpu", "rounds", "targets")


def label(setting):
    return f"{setting[0]}@{setting[1]}"


def check(row, setting, ids):
    arm, k = setting
    assert row["arm"] == arm and row["k"] == k and row["inserted"] == 0
    assert row["temperature"] == 0 and row["input_tokens"] == len(ids)
    parts = [n for _, n in row["chunks"]]
    if k:
        assert row["proposer_widths"].get(str(k), 0) > 0
        assert parts == policy.simulate(ids, row["ids"], k, arm), (row["case"], setting)
    else:
        assert arm == "single" and parts == list(range(1, row["generated"] + 1))
        assert row["counts"].get("draft_tokens", 0) == 0
    return {
        "number": row["number"],
        "case": row["case"],
        "setting": label(setting),
        "tokens": row["generated"],
        "steps": len(parts) - 1,
        "full": sum(b - a == k + 1 for a, b in pairwise(parts)),
        "exact": int(row.get("right", False)),
    }


def load(folder=DATA, *, design=original):
    items, ids, refs = (deck if design is original else design).load()
    meta = json.loads((folder / "experiment.json").read_text())
    maximum = meta["max_width"]
    assert maximum in design.RESOURCES
    routes = design.arms(maximum)
    assert [tuple(p) for p in meta["arms"]] == routes
    assert meta["serial"] and meta["method"] == "ngram_gpu"
    assert meta["verifier"] == "standard" and meta["max_model_len"] == design.MAX_LEN
    assert meta["groups"] == list(design.GROUPS) and meta["repeats"] == design.REPEATS
    assert (meta["kv_mib"], meta["allocator_fraction"]) == design.RESOURCES[maximum]
    head = meta["output"]
    assert (
        head["tied"]
        and head["shape"] == [248320, 2560]
        and head["bytes"] == 248320 * 2560 * 2
    )
    assert head["dtype"] in ("torch.float16", "torch.bfloat16")
    warm = analyse.read(folder / "prime.jsonl")
    rows = analyse.read(folder / "result.jsonl")
    followup.ordered(warm + rows, 0)
    prime = next(i for i in items if i["group"] == "edits")
    count = sum(r["group"] in design.GROUPS for r in items) * design.REPEATS
    assert count == (96 if design is original else 128)
    assert len(rows) == len(routes) * count
    for r, setting in zip(warm, routes, strict=True):
        analyse.validate(
            r, dict(prime, case="prime-original", cap=64), single=not setting[1]
        )
        check(r, setting, ids[prime["case"]])
    jobs = original.lab.plan(items, design.GROUPS, routes, design.REPEATS)
    sequence = (
        (item, rep, idx, setting)
        for item, order, rep in jobs
        for idx, setting in enumerate(order)
    )
    steps = []
    for row, (item, rep, idx, setting) in zip(rows, sequence, strict=True):
        prompt = ids[item["case"]]
        followup.check(
            row, item, prompt, refs, rep, idx, label(setting), single=not setting[1]
        )
        steps.append(check(row, setting, prompt))
    return rows, steps, list(map(label, routes))


def reference(rows, sprint):
    # Never pair timings across engines. Describe token and exact-answer
    # agreement with an independent Sprint trace on identical prompts only.
    by_case = {
        (r["case"], r["rep"]): r
        for r in sprint
        if r["arm"] == "english" and r["k"] == 4
    }
    for r in rows:
        other = by_case[r["case"], r["rep"]]
        assert all(
            r[k] == other[k]
            for k in (
                "seed",
                "temperature",
                "cap",
                "digest",
                "input_hash",
                "input_tokens",
            )
        )
        yield {
            "group": r["group"],
            "setting": r["setting"],
            "case": r["case"],
            "rep": r["rep"],
            "same_ids": int(r["ids"] == other["ids"]),
            "same_text": int(
                r["reply"] == other["reply"] and r["finish"] == other["finish"]
            ),
            "sprint_exact": int(other["right"]),
            "original_exact": int(r["right"]),
        }


def run(out, folder, compare, design=original, prefix="head_"):
    rows, steps, settings = load(folder, design=design)
    summary = []
    paired = []
    cohorts = []
    for group, arms in followup.groups(rows).items():
        for s in settings:
            summary.append({"group": group, "setting": s, **followup.summary(arms[s])})
        for a, b in combinations(settings, 2):
            desc = {"group": group, "control": a, "test": b}
            body, slices = followup.paired(arms[a], arms[b])
            paired.append({**desc, **body})
            for name, part in slices:
                cohorts.append({**desc, "subset": name, **part})
    series = [summary, paired, cohorts, [followup.telemetry(rows, folder)], steps]
    if compare:
        import results

        sprint, _ = results.load(compare)
        series.append(list(reference(rows, sprint)))
    for name, table in zip(SHEETS[: len(series)], series, strict=True):
        analyse.write(out / (prefix + name + ".csv"), table)
    print(len(rows), "verified original-head requests,", len(paired), "comparisons")
    return rows, settings


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    run(args.out, args.data, args.compare)
