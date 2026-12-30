"""Replay every copy decision from the verified prefix and recompute paired times."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import deck
import followup
import policy
import trial
from deck import analyse

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SHEETS = ("summary", "paired", "cohorts", "gpu", "rounds", "choice")


def check_route(r, prompt, label):
    arm, k = trial.lab.unpack(label, 4)
    assert r["k"] == k and r["arm"] == arm
    assert r["outer_ms"] >= r["e2e_ms"] > 0
    actual = [n for _, n in r["chunks"]]
    rounds = len(actual) - 1
    floor = (r["generated"] - 1 + k) // (k + 1)
    assert floor <= rounds == r["counts"]["drafts"]
    if arm in trial.selector.COPY:
        assert r["copy_calls"] >= rounds and r["inserted"] == 0
        predicted = policy.simulate(prompt, r["ids"], k, arm)
        assert predicted == actual, (
            r["case"],
            arm,
            r["number"],
            predicted[:12],
            actual[:12],
        )
        reason = "copy"
    else:
        assert r["copy_calls"] == 0
        followup.neural(r, prompt)
        reason = "neural"
    return {
        "number": r["number"],
        "case": r["case"],
        "setting": label,
        "source": reason,
        "tokens": len(r["ids"]),
        "rounds": rounds,
        "ideal": floor,
        "extra": rounds - floor,
        "calls": r["copy_calls"],
    }


def load(folder=DATA):
    records, prompts, refs = deck.load()
    config = json.loads((folder / "experiment.json").read_text())
    assert config["arms"] == list(trial.ARMS) and config["groups"] == list(trial.GROUPS)
    assert config["repeats"] == trial.REPEATS and config["serial"]
    assert config["native_min"] == 1 and config["native_max"] == 5
    assert config["alignment_window"] == policy.WINDOW and not config["gaps"]
    assert config["verifier"] == "block" and config["target"] == "Sprint 4B W4 top64"
    warm = analyse.read(folder / "prime.jsonl")
    rows = analyse.read(folder / "result.jsonl")
    assert len(warm) == 4 and len(rows) == 768
    followup.ordered(warm + rows, trial.START)
    prime = next(r for r in records if r["group"] == "edits")
    for row, label in zip(warm, trial.ARMS, strict=True):
        analyse.validate(row, dict(prime, case="prime-copy", cap=96))
        check_route(row, prompts[prime["case"]], label)
    checks = []
    jobs = trial.lab.plan(records, trial.GROUPS, trial.ARMS, trial.REPEATS)
    expected = (
        (item, rep, ordinal, label)
        for item, order, rep in jobs
        for ordinal, label in enumerate(order)
    )
    for row, (item, rep, ordinal, label) in zip(rows, expected, strict=True):
        ids = prompts[item["case"]]
        followup.check(row, item, ids, refs, rep, ordinal, label)
        checks.append(check_route(row, ids, label))
    return rows, checks


def choices(group, arms):
    # Include every prompt, with timing and outcome combined across repeats.
    key_ref = {r["case"] for r in arms[trial.ARMS[0]].values()}
    for case in sorted(key_ref):
        data = {
            arm: [arms[arm][case, i] for i in range(trial.REPEATS)]
            for arm in trial.ARMS
        }
        flat = [r for records in data.values() for r in records]
        yield {
            "group": group,
            "case": case,
            "input": flat[0]["input_tokens"],
            "unique_answers": len({(r["reply"], r["finish"]) for r in flat}),
            "unique_id_sequences": len({tuple(r["ids"]) for r in flat}),
            "always_exact": int(all(r["right"] for r in flat)),
            **{
                f"{k}_s": sum(r["e2e_ms"] for r in records) / 1000
                for k, records in data.items()
            },
            **{
                f"{k}_rounds": sum(int(r["counts"]["drafts"]) for r in records)
                for k, records in data.items()
            },
        }


def run(out, folder, sensors):
    rows, checks = load(folder)
    summary = []
    paired = []
    subsets = []
    selection = []
    for group, arms in followup.groups(rows).items():
        selection.extend(choices(group, arms))
        for arm in trial.ARMS:
            summary.append(
                {"group": group, "setting": arm, **followup.summary(arms[arm])}
            )
        for a, b in combinations(trial.ARMS, 2):
            desc = {"group": group, "control": a, "test": b}
            body, parts = followup.paired(arms[a], arms[b])
            paired.append({**desc, **body})
            for name, part in parts:
                subsets.append({**desc, "subset": name, **part})
    sheets = [
        summary,
        paired,
        subsets,
        [followup.telemetry(rows, sensors)],
        checks,
        selection,
    ]
    for name, table in zip(SHEETS, sheets, strict=True):
        analyse.write(out / (name + ".csv"), table)
    copy = [r for r in checks if r["source"] == "copy"]
    print(
        len(rows),
        "verified requests,",
        sum(r["rounds"] for r in copy),
        "GPU copy rounds replayed,",
        len(selection),
        "prompts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--sensors", type=Path, default=deck.V / "data/lengths")
    args = p.parse_args()
    run(args.out, args.data, args.sensors)
