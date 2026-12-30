"""Rebuild the proposed-temperature choice, assignment and outcomes."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vocabulary"))
import followup
import writing
from writing import analyse
from writing import sampler_trial as trial

DATA = HERE / "data"
SHEETS = ("summary", "paired", "cohorts", "gpu", "repetition")


def repeated(text, n=12):
    words = re.findall(r"\w+", text.casefold())
    counts = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    total = counts.total()
    return {
        "windows": total,
        "duplicates": total - len(counts),
        "repeat_pct": 100 * (total - len(counts)) / total if total else 0,
        "most_frequent": max(counts.values(), default=0),
    }


def temperature(r, label):
    a, b = r["temperatures"]
    assert r["scale_name"] == label and r["scale"] == trial.SCALES[label]
    assert abs(a - 0.7) < 1e-6 and abs(b - a * r["scale"]) < 1e-6
    assert r["arm"] == "english" and r["k"] == 4 and r["temperature"] == 0.7


def rows_for(items, choice):
    for item, order, rep in trial.plan(items, choice):
        for ordinal, label in enumerate(order):
            yield item, rep, ordinal, label


def load(folder=DATA):
    items, ids, refs = writing.load()
    meta = json.loads((folder / "experiment.json").read_text())
    assert meta["verifier"] == "block" and meta["scales"] == trial.SCALES
    assert meta["width"] == 4 and meta["temperature"] == 0.7
    assert meta["confirmation_seed_delta"] == trial.SEED_DELTA
    warm = analyse.read(folder / "prime.jsonl")
    file = folder / "result.jsonl"
    rows = analyse.read(file)
    followup.ordered(warm + rows, trial.FIRST)
    assert len(rows) == 336 and len(warm) == 4
    first = next(r for r in items if r["group"] == "pilot")
    for row, label in zip(warm, trial.SCALES, strict=True):
        temperature(row, label)
        analyse.validate(row, dict(first, case="prime-scale", cap=64))
        followup.neural(row, ids[first["case"]])
    pilot = meta["pilot_requests"]
    assert pilot == 120
    original = b"".join(file.read_bytes().splitlines(keepends=True)[:pilot])
    assert hashlib.sha256(original).hexdigest() == meta["pilot_hash"]
    for data, choice in ((rows[:pilot], None), (rows[pilot:], meta["candidate"])):
        for r, (item, rep, ordinal, label) in zip(
            data, rows_for(items, choice), strict=True
        ):
            temperature(r, label)
            prompt = ids[item["case"]]
            followup.check(r, item, prompt, refs, rep, ordinal, label)
            followup.neural(r, prompt)
            r["repetition"] = repeated(r["reply"])
            assert (r["right"] is not None) == (r["group"] == "checks")
        if choice is None:
            assert trial.candidate(data) == meta["candidate"]
    return rows, meta["candidate"]


def missing_samples(rows, readings, threshold=2.0):
    """Whole prompts touched by gaps in device telemetry, across both seeds."""
    times = [r[0] for r in readings]
    gaps = [(a, b) for a, b in pairwise(times) if b - a > threshold]
    return {
        r["case"]
        for r in rows
        if any(r["epoch"] < b and r["epoch"] + r["e2e_ms"] / 1000 > a for a, b in gaps)
    }


def run(out, folder, sensors):
    rows, candidate = load(folder)
    affected = missing_samples(rows, followup.device.samples(sensors / "samples.gpu"))
    summary = []
    paired = []
    subsets = []
    repetitions = []
    for group, arms in followup.groups(rows).items():
        for arm in trial.SCALES if group == "pilot" else ["stock", candidate]:
            data = arms[arm]
            desc = {
                "group": group,
                "scale_name": arm,
                "scale": trial.SCALES[arm],
                "draft_temperature": 0.7 * trial.SCALES[arm],
            }
            spans = duplicates = 0
            maximum = 0
            for r in data.values():
                rep = r["repetition"]
                spans += rep["windows"]
                duplicates += rep["duplicates"]
                maximum = max(maximum, rep["repeat_pct"])
                repetitions.append(
                    {
                        **desc,
                        "case": r["case"],
                        "seed": r["seed"],
                        "finish": r["finish"],
                        **rep,
                    }
                )
            summary.append(
                {
                    **desc,
                    **followup.summary(data),
                    "repeated_pct": 100 * duplicates / spans if spans else 0,
                    "worst_repeat_pct": maximum,
                    "n_above_10_pct": sum(
                        r["repetition"]["repeat_pct"] > 10 for r in data.values()
                    ),
                }
            )
            if arm != "stock":
                fields = {"group": group, "control": "stock", "test": arm}
                body, parts = followup.paired(arms["stock"], data)
                paired.append({**fields, **body})
                for name, part in parts:
                    subsets.append({**fields, "subset": name, **part})
                if group == "writing":
                    # Descriptive sensitivity checks. The pilot-selected
                    # comparison above keeps every request.
                    for name, excluded in [
                        ("no-sample-gap", affected),
                        (
                            "no-high-repeat",
                            {
                                r["case"]
                                for r in rows
                                if r["group"] == group
                                and r["repetition"]["repeat_pct"] > 10
                            },
                        ),
                    ]:
                        obs = [
                            (arms["stock"][key], other)
                            for key, other in data.items()
                            if key[0] not in excluded
                        ]
                        if obs:
                            subsets.append(
                                {
                                    **fields,
                                    "subset": name,
                                    **followup.cohorts.describe(obs),
                                }
                            )
    sheets = [
        summary,
        paired,
        subsets,
        [followup.telemetry(rows, sensors)],
        repetitions,
    ]
    for name, table in zip(SHEETS, sheets, strict=True):
        analyse.write(out / (name + ".csv"), table)
    print(
        len(rows), "verified sampled requests, selected scale", trial.SCALES[candidate]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument(
        "--sensors", type=Path, default=writing.HERE.parent / "vocabulary/data/lengths"
    )
    args = p.parse_args()
    run(args.out, args.data, args.sensors)
