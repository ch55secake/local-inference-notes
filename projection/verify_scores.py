"""Replay the within-engine target comparison and score diagnostics offline."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("vocabulary", "sampling")]
import device
import followup
import stage_targets
from assess import repeated
from stage_targets import heads, writing
from writing import analyse, proof

DATA = HERE / "data"


def input_table():
    items = stage_targets.deck()
    _, fresh, refs = writing.load()
    ids = proof.inputs(list(stage_targets.stage.prompts())) | fresh
    return items, ids, refs


def check(r, setting, prompt):
    head, k = heads.lab.unpack(setting, 4)
    assert r["head"] == head and r["arm"] == heads.DRAFT and r["k"] == k
    digest = hashlib.sha256(json.dumps(prompt, separators=(",", ":")).encode())
    assert digest.hexdigest() == r["input_hash"]
    counts = {int(n): v for n, v in r["projection_calls"].items()}
    assert all(v > 0 and isinstance(v, int) for v in counts.values())
    assert set(counts) <= {1, k + 1} and counts.get(1) == 1
    assert len(r["chunks"]) <= sum(counts.values()) <= r["steps"] + 1
    return followup.neural(r, prompt)


def delivered(r):
    """Rows at released prefixes, excluding rejected and unused positions."""
    blocks = r["scores"]
    assert len(blocks) >= len(r["chunks"]) and len(blocks[0]) == 1
    seen = 0
    selected = []
    for i, (_, end) in enumerate(r["chunks"]):
        block = blocks[i]
        assert 0 < end - seen <= len(block)
        selected.extend(block[: end - seen])
        seen = end
    assert len(selected) == r["generated"]
    if r["temperature"] == 0:
        assert [t[0] for t in selected] == r["ids"], r["case"]
    return selected


def load(folder=DATA):
    items, ids, refs = input_table()
    m = json.loads((folder / "experiment.json").read_text())
    assert tuple(m["sampled"]) == heads.SAMPLE and tuple(m["code"]) == heads.CODE
    assert m["shape"] == [248320, 2560] and m["dtype"] == "torch.bfloat16"
    assert m["serial"] and m["widths"] == [6, 4] and m["verifier"] == "block"
    assert m["original"] != m["sprint"] == "LocalProjection"
    assert m["drafter"] == heads.DRAFT and m["draft_scale"] == 0.8
    assert tuple(m["groups"]) == heads.GROUPS and m["repeats"] == 2
    primes, rows, probes = [
        analyse.read(folder / (name + ".jsonl"))
        for name in ("prime", "result", "scores")
    ]
    assert [len(primes), len(rows), len(probes)] == [8, 576, 90]
    followup.ordered(primes + rows + probes, 0)
    for base, group in ((0, "new-code"), (4, "checks")):
        item = next(i for i in items if i["group"] == group)
        for r, setting in zip(primes[base : base + 4], heads.SAMPLE, strict=True):
            analyse.validate(r, dict(item, case="prime-" + group, cap=48))
            check(r, setting, ids[item["case"]])
    order = (
        (item, rep, i, k)
        for item, arms, rep in heads.plan(items)
        for i, k in enumerate(arms)
    )
    details = []
    for r, (item, rep, index, setting) in zip(rows, order, strict=True):
        inp = ids[item["case"]]
        followup.check(r, item, inp, refs, rep, index, setting)
        assert "scores" not in r
        audit = check(r, setting, inp)
        r["repetition"] = repeated(r["reply"])
        details.append(
            {
                "number": r["number"],
                "case": r["case"],
                "setting": setting,
                "calls": sum(r["projection_calls"].values()),
                **audit,
            }
        )
    for r, item in zip(probes, heads.probes(items), strict=True):
        analyse.validate(r, item)
        inp = ids[item["case"]]
        assert len(inp) == r["input_tokens"]
        check(r, "tied@4", inp)
        chunks = r["scores"]
        assert Counter(map(len, chunks)) == {
            int(k): v for k, v in r["projection_calls"].items()
        }
        assert len(chunks[0]) == 1 and all(len(b) == r["k"] + 1 for b in chunks[1:])
        for scores in chunks:
            for a, b, tv in scores:
                assert type(a) is int and type(b) is int
                assert 0 <= a < 248320 and 0 <= b < 248320 and 0 <= tv <= 1.000001
        delivered(r)
    return rows, details, probes


def diagnostics(records):
    for group in ("all", *heads.GROUPS):
        panel = [r for r in records if group == "all" or r["group"] == group]
        for source, tuples in [
            ("first", [r["scores"][0][0] for r in panel]),
            ("delivered", [item for r in panel for item in delivered(r)]),
            (
                "all-scored",
                [item for r in panel for block in r["scores"] for item in block],
            ),
        ]:
            values = [t[2] for t in tuples]
            yield {
                "group": group,
                "position": source,
                "requests": len(panel),
                "rows": len(tuples),
                "different_top": sum(a != b for a, b, _ in tuples),
                "over_one_pct": sum(v > 0.01 for v in values),
                "mean_tv_pct": 100 * sum(values) / len(values),
                "median_tv_pct": 100 * median(values),
                "p95_tv_pct": 100 * analyse.q(values, 0.95),
                "max_tv_pct": 100 * max(values),
            }


def change(a, b):
    """Report the first differing token, including unequal-length prefixes."""
    assert (a["case"], a["rep"], a["input_hash"], a["seed"]) == (
        b["case"],
        b["rep"],
        b["input_hash"],
        b["seed"],
    )
    first, x, y = next(
        (
            (i, x, y)
            for i, (x, y) in enumerate(zip_longest(a["ids"], b["ids"]), 1)
            if x != y
        ),
        (None, None, None),
    )
    assert first is not None or a["reply"] == b["reply"]
    entry = {
        "case": a["case"],
        "pass": a["rep"] + 1,
        "seed": a["seed"],
        "same_ids": int(first is None),
        "first_change": first,
        "a_id": x,
        "b_id": y,
    }
    for key, row in [("a", a), ("b", b)]:
        for name in ("number", "generated", "e2e_ms", "finish", "right"):
            entry[key + "_" + name] = row[name]
        entry[key + "_repeat_pct"] = row["repetition"]["repeat_pct"]
    return entry


def repeats(rows, folder=DATA):
    """Same request in two passes. These are repeats, not interventions."""
    groups = followup.groups(rows)["new-edits"]
    gpu = list(device.samples(folder / "samples.gpu"))
    for arm in heads.CODE:
        panel = groups[arm]
        for (key, rep), a in panel.items():
            if rep != 0:
                continue
            b = panel[key, 1]
            for field in ("input_hash", "seed", "ids", "reply", "finish", "right"):
                assert a[field] == b[field]
            yield tuple(dict(r, sampling=wait_samples(gpu, r)) for r in (a, b))


def wait_samples(gpu, row):
    begin = row["epoch"]
    end = begin + row["visible_ms"] / 1000
    return [
        [round((stamp - begin) * 1000, 2), util]
        for stamp, _, _, util, *_ in gpu
        if begin < stamp < end
    ]


def start_table(rows, folder):
    for pair in repeats(rows, folder):
        for r in pair:
            yield {
                "number": r["number"],
                "setting": r["setting"],
                "case": r["case"],
                "pass": r["rep"] + 1,
                "prompt_tokens": r["input_tokens"],
                "tokens": r["generated"],
                "first_ms": r["visible_ms"],
                "total_ms": r["e2e_ms"],
                "gpu_samples_before_text": len(r["sampling"]),
                "gpu_zero_before_text": sum(u == 0 for _, u in r["sampling"]),
                **r["proc"],
            }


def run(out, folder):
    rows, details, probes = load(folder)
    summary = []
    matches = []
    cohorts = []
    changes = []
    for group, arms in followup.groups(rows).items():
        settings = heads.SAMPLE if group in ("writing", "checks") else heads.CODE
        assert set(arms) == set(settings)
        for setting in settings:
            items = arms[setting]
            repeats = [r["repetition"] for r in items.values()]
            windows = sum(o["windows"] for o in repeats)
            duplicates = sum(o["duplicates"] for o in repeats)
            summary.append(
                {
                    "group": group,
                    "setting": setting,
                    **followup.summary(items),
                    "repeated_pct": 100 * duplicates / windows if windows else 0,
                    "worst_repeat_pct": max(o["repeat_pct"] for o in repeats),
                }
            )
        for left, right in combinations(settings, 2):
            result, slices = followup.paired(arms[left], arms[right])
            labels = {"group": group, "control": left, "test": right}
            matches.append({**labels, **result})
            paired = [change(a, arms[right][k]) for k, a in arms[left].items()]
            assert len(paired) == result["pairs"]
            assert sum(r["same_ids"] for r in paired) == result["same_ids"]
            changes.extend({**labels, **r} for r in paired)
            for name, part in slices:
                cohorts.append({**labels, "subset": name, **part})
    tables = {
        "summary": summary,
        "paired": matches,
        "cohorts": cohorts,
        "gpu": [followup.telemetry(rows, folder)],
        "rounds": details,
        "diagnostics": list(diagnostics(probes)),
        "changes": changes,
        "starts": list(start_table(rows, folder)),
    }
    for key, data in tables.items():
        analyse.write(out / (key + ".csv"), data)
    print(len(rows), "timed requests verified,", len(probes), "score probes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--data", type=Path, default=DATA)
    args = p.parse_args()
    run(args.out, args.data)
