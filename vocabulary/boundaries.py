"""Test whether missing IDs actually land at observed verification boundaries.

The HTTP client recorded cumulative token counts at stream events but not the
generation IDs. Use only material with matching lengths and usable boundaries.
"""

import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path

from analyse import DATA, read, write
from generalize import fresh
from screen import TAIL, min_blocks, templates

HERE = Path(__file__).resolve().parent


def evidence():
    ident = {row["tag"]: row for row in fresh() if row["group"] == "new-edits"}
    english, other = map(set, templates())
    out = []
    for name in ("installed", "installed-reverse"):
        for r in read(DATA / name / "result.jsonl"):
            if r["group"] != "new-edits":
                continue
            k = r["k"]
            text = ident[r["case"]]
            # The service counts one stop symbol, in the always-available tail.
            # Its actual identity does not affect any of the calculations.
            ids = text["reply"] + [TAIL]
            counts = [c for _, c in r["chunks"]]
            steps = int(r["counts"]["drafts"])
            stops = r["finish"] == "stop"
            aligned = (
                stops
                and len(ids) == r["generated"]
                and counts[0] == 1
                and counts[-1] == len(ids)
                and len(counts) == steps + 1
                and all(a < b <= a + k + 1 for a, b in pairwise(counts))
            )
            if not aligned:
                out.append({"run": name, "case": r["case"], "k": k, "usable": False})
                continue
            marks = Counter()
            outside = {i for i, t in enumerate(ids) if t < TAIL and t not in english}
            for a, b in pairwise(counts):
                closed = b - 1 in outside
                marks["ending_miss"] += closed
                marks["internal_miss"] += sum(i in outside for i in range(a, b - 1))
                if b == len(ids):
                    continue
                if b - a < k + 1:
                    marks["short"] += 1
                    marks["short_miss"] += closed
                else:
                    marks["full_miss"] += closed
            assert marks["ending_miss"] + marks["internal_miss"] + (
                0 in outside
            ) == len(outside)
            lower = min_blocks(ids, english, k)
            optimistic = (len(ids) - 1 + k) // (k + 1)
            assert lower >= optimistic
            out.append(
                {
                    "run": name,
                    "case": r["case"],
                    "k": k,
                    "usable": True,
                    "steps": steps,
                    "ideal_full": optimistic,
                    "ideal_english": lower,
                    "ideal_output": min_blocks(ids, other, k),
                    "ideal_output_input": min_blocks(
                        ids, other | set(text["prompt"]), k
                    ),
                    "misses": len(outside),
                    "first_missing": int(0 in outside),
                    "has_input": sum(ids[i] in text["prompt"] for i in outside),
                    **{
                        m: marks[m]
                        for m in (
                            "ending_miss",
                            "internal_miss",
                            "short",
                            "short_miss",
                            "full_miss",
                        )
                    },
                }
            )
    return out


def main(directory):
    rows = evidence()
    summaries = []
    for name in ("installed", "installed-reverse"):
        for k in (4, 6):
            group = [r for r in rows if r["run"] == name and r["k"] == k]
            pick = [r for r in group if r["usable"]]
            assert len(group) == 24
            totals = {key: sum(r[key] for r in pick) for key in list(pick[0])[4:]}
            summary = {
                "run": name,
                "k": k,
                "usable": len(pick),
                "dropped": len(group) - len(pick),
                **totals,
                "pct_short_missing": 100 * totals["short_miss"] / totals["short"],
            }
            summaries.append(summary)
            print(
                name,
                k,
                len(pick),
                totals["short_miss"],
                "/",
                totals["short"],
                f"({summary['pct_short_missing']:.2f}%)",
            )
    write(directory / "boundaries.csv", summaries)
    write(directory / "boundary_cases.csv", sorted(rows, key=lambda r: not r["usable"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    main(p.parse_args().out)
