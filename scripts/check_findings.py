"""Replay the four serving examples from the saved evidence, with no model or GPU."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "midrange"))
from page_copy import order, runs_per_page


def rows(name, **filters):
    with (ROOT / "midrange/tables" / name).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if all(row[k] == str(v) for k, v in filters.items()):
                yield row


def records(name):
    with (ROOT / name).open() as stream:
        for line in stream:
            yield json.loads(line)


def page_copy():
    capture = json.loads((ROOT / "midrange/data/copies/first.json").read_text())
    before = after = 0
    for view in capture["views"]:
        shape = (1, *view["shape"])
        strides = (view["pitch"], *view["strides"])
        axes = order(shape, strides) or range(len(shape))
        ordered = [shape[i] for i in axes], [strides[i] for i in axes]
        old = runs_per_page(shape, strides) * view["copies"]
        new = runs_per_page(*ordered) * view["copies"]
        assert (old, new) == (view["before"], view["after"])
        before += old
        after += new
    assert (before, after) == (82976, 68)
    main = list(rows("page-copy/copy_pairs.csv", profile="copies", suite="main"))
    assert len(main) == 30 and all(r["same_text"] == "1" for r in main)
    (example,) = (r for r in main if r["case"] == "65536-harbour")
    assert example["old_reuse"] == example["new_reuse"] == "65472"
    times = tuple(round(float(example[key + "_first_ms"])) for key in ("old", "new"))
    assert times == (165, 98)
    for offset, expected in (("partial", 66.05), ("aligned", 0.22)):
        pairs = list(
            rows("page-copy/within_pairs.csv", profile="within", offset=offset)
        )
        assert len(pairs) == 36
        assert all(r["same_reply"] == r["both_correct"] == "1" for r in pairs)
        saving = median(
            float(r["old_first_ms"]) - float(r["new_first_ms"]) for r in pairs
        )
        assert round(saving, 2) == expected
    print(
        f"Page copy    {before:,} → {after} runs, {times[0]} → {times[1]} ms to first text"
    )


def marker():
    positions = {
        r["profile"]: r
        for r in rows("growing-chats/marker_tokens.csv", log="B", turn=33)
    }
    old, new = positions["turn90"], positions["prior90"]
    assert old["digest"] == new["digest"]
    assert old["previous_digest"] == new["previous_digest"]
    assert int(old["before"]) - int(old["common"]) == 4
    excess = int(old["found"]) - int(old["common"])
    assert excess == 2 and old["reused"] == "0"
    assert int(new["found"]) <= int(new["last_safe"]) <= int(new["common"])
    assert new["reused"] == new["found"] == "68992"
    (pair,) = rows("growing-chats/marker_pairs.csv", case="pair-1-0-32")
    assert pair["same_history"] == "1" and pair["same_reply"] == "0"
    assert pair["base_first_ms"] == old["first_ms"] == "36490"
    assert pair["more_first_ms"] == new["first_ms"] == "801"
    print(
        f"Chat marker  {excess} tokens past the prefix, 36.49 s → 801 ms, text changed"
    )


def eviction():
    trials = []
    for profile in ("seven", "aligned"):
        # Discard the first read. The published total includes client hint time.
        edits = list(records(f"midrange/data/{profile}/edits.trace"))[1:]
        assert len(edits) == 12 and sum(r["correct"] for r in edits) == 11
        assert edits[9]["reused"] - edits[10]["prefix"] == 32
        trials.append(edits)
    for a, b in zip(*trials, strict=True):
        assert (a["sha256"], a["reply"]) == (b["sha256"], b["reply"])
    assert [edits[10]["reused"] for edits in trials] == [0, 54144]
    waits = [round(edits[10]["visible_ms"] / 1000, 2) for edits in trials]
    assert waits == [34.09, 7.85]
    totals = [sum(r["hint_ms"] + r["e2e_ms"] for r in edits) / 1000 for edits in trials]
    assert [round(x, 2) for x in totals] == [70.57, 44.39]
    print(f"Revision 11  {waits[0]} → {waits[1]} s, same replies on all 12 revisions")


def vocabulary():
    variants = {"english": {}, "english+input": {}}
    for r in records("vocabulary/data/lists/result.jsonl"):
        if r["group"] == "new-edits" and r["arm"] in variants and r["k"] == 4:
            cases = variants[r["arm"]]
            assert r["case"] not in cases
            cases[r["case"]] = r
    old, new = variants.values()
    assert len(old) == 24 and old.keys() == new.keys()
    for key, a in old.items():
        b = new[key]
        assert a["ids"] == b["ids"] and a["finish"] == b["finish"] == "stop"
        assert a["e2e_ms"] > b["e2e_ms"]
    inserted = [r["inserted"] for r in new.values()]
    assert (min(inserted), median(inserted), max(inserted)) == (8, 20, 36)
    tokens = sum(len(r["ids"]) for r in old.values())
    times = [sum(r["e2e_ms"] for r in cases.values()) for cases in (old, new)]
    saved = 100 * (1 - times[1] / times[0])
    assert tokens == 5194 and round(saved, 1) == 19.3
    print(
        f"Draft rows   {saved:.1f}% less elapsed time, {tokens:,} identical output IDs"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    page_copy()
    marker()
    eviction()
    vocabulary()
