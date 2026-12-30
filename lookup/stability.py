"""Describe the first ID change in matched greedy replies and repeat runs.

The CSV records the position in the delivered block, not an inferred logit
margin. An endpoint alone cannot distinguish EOS from a rejected candidate.
"""

import argparse
from itertools import combinations, zip_longest
from pathlib import Path

import head_results
import wide
from deck import analyse
from head_results import followup

HERE = Path(__file__).resolve().parent


def place(r, idx):
    """Use a zero-based output index and return a one-based position in its block."""
    if idx >= len(r["ids"]):
        return None, "ended", None
    token = r["ids"][idx]
    if idx == 0:
        return token, "first", 1
    if r["k"] == 0:
        return token, "single", 1
    previous = 0
    for _, edge in r["chunks"]:
        if edge > idx:
            pos = idx - previous + 1
            assert 1 <= pos <= r["k"] + 1
            if edge > idx + 1:
                return token, "inside", pos
            if pos == r["k"] + 1:
                return token, "bonus", pos
            if edge < len(r["ids"]):
                return token, "correction", pos
            return token, "final", pos
        previous = edge
    raise ValueError("No block for differing token")


def compare(a, b):
    for key in ("input_hash", "case", "group", "temperature", "cap"):
        assert a[key] == b[key]
    assert a["temperature"] == 0
    idx = next(
        (i for i, (x, y) in enumerate(zip_longest(a["ids"], b["ids"])) if x != y),
        None,
    )
    if idx is None:
        assert (a["reply"], a["finish"]) == (b["reply"], b["finish"])
    row = {
        "group": a["group"],
        "case": a["case"],
        "a": a["setting"],
        "b": b["setting"],
        "pass_a": a["rep"] + 1,
        "pass_b": b["rep"] + 1,
        "same_ids": int(idx is None),
        "same_text": int(a["reply"] == b["reply"]),
        "first_change": idx + 1 if idx is not None else None,
    }
    for label, r in (("a", a), ("b", b)):
        token, kind, pos = place(r, idx) if idx is not None else (None,) * 3
        row.update(
            {
                "exact_" + label: int(r["right"]),
                "token_" + label: token,
                "event_" + label: kind,
                "position_" + label: pos,
            }
        )
    return row


def comparisons(rows, arms):
    for group in followup.groups(rows).values():
        for a, b in combinations(arms, 2):
            assert group[a].keys() == group[b].keys()
            for key in group[a]:
                yield compare(group[a][key], group[b][key])
        for label in arms:
            batch = group[label]
            for (case, rep), r in batch.items():
                if rep == 0:
                    yield compare(r, batch[case, 1])


def run(out, long):
    if long:
        rows, _, arms = head_results.load(HERE / "wide", design=wide)
    else:
        rows, _, arms = head_results.load()
    records = list(comparisons(rows, arms))
    assert len(records) == len(rows) * len(arms) // 2
    analyse.write(
        out / ("wide_stability.csv" if long else "head_stability.csv"), records
    )
    repeats = [r for r in records if r["a"] == r["b"]]
    print(sum(r["same_ids"] for r in repeats), "/", len(repeats), "unchanged repeats")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--wide", action="store_true")
    args = p.parse_args()
    run(args.out, args.wide)
