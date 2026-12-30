"""Replay GPU-generated greedy answers under alternative proposals on the CPU."""

import argparse
import json
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import policy

HERE = Path(__file__).resolve().parent
V = HERE.parent / "vocabulary"
sys.path.insert(0, str(V))
import analyse
import proof
import stage

WIDTHS = (4, 8, 12, 15, 23, 31)
PANEL = ("edits", "last", "new-edits", "new-code", "functions", "stories")


def examples():
    deck = list(stage.prompts())
    prompts = proof.inputs(deck)
    for row in analyse.read(V / "data/lists/result.jsonl"):
        if row["arm"] != "english" or row["group"] not in PANEL:
            continue
        assert row["temperature"] == 0
        key = row["case"]
        yield row["group"], key, prompts[key], row["ids"]


def inspect(record, k, mode):
    group, case, source, answer = record
    ends = policy.simulate(source, answer, k, mode)
    sizes = [b - a for a, b in pairwise(ends)]
    assert ends[0] == 1 and ends[-1] == len(answer)
    assert all(1 <= n <= k + 1 for n in sizes)
    return {
        "group": group,
        "case": case,
        "mode": mode,
        "k": k,
        "tokens": len(answer),
        "rounds": len(sizes),
        "full": sizes.count(k + 1),
        "single": sizes.count(1),
        "unrestricted": (len(answer) - 1 + k) // (k + 1),
    }


def run(out):
    records = list(examples())
    assert len(records) == len({r[1] for r in records}) == 108
    with (out / "screen_cases.jsonl").open("w") as fp:
        totals = []
        for k in WIDTHS:
            for mode in policy.MODES:
                for group in PANEL:
                    r = Counter()
                    for rec in records:
                        if rec[0] != group:
                            continue
                        row = inspect(rec, k, mode)
                        r.update(
                            {
                                x: row[x]
                                for x in (
                                    "tokens",
                                    "rounds",
                                    "full",
                                    "single",
                                    "unrestricted",
                                )
                            }
                        )
                        r["requests"] += 1
                        print(json.dumps(row, separators=(",", ":")), file=fp)
                    totals.append(
                        {
                            "group": group,
                            "mode": mode,
                            "k": k,
                            **r,
                            "advance": (r["tokens"] - r["requests"]) / r["rounds"],
                        }
                    )
    analyse.write(out / "screen.csv", totals)
    print(len(records), "fixed answers,", len(totals), "summaries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE)
    run(ap.parse_args().out)
