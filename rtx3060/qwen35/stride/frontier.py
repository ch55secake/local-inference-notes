"""Estimate a break-even cost for each draft from the already-collected 4B traces."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "warm" / "data"


def measure(rows):
    steps = sum(r["counts"]["drafts"] for r in rows)
    accepted = [
        sum(r["counts"][f"accepted_tokens_per_pos_{p}"] for r in rows) for p in range(4)
    ]
    if not all(
        r["isolated"] and r["counts"]["draft_tokens"] == r["counts"]["drafts"] * 4
        for r in rows
    ):
        raise ValueError("Expected isolated four-draft requests.")
    if not steps or not all(a >= b for a, b in zip([steps] + accepted, accepted)):
        raise ValueError("Invalid acceptance pattern")
    # Use the median of the per-request average step times. No request removed.
    step = median(
        (r["e2e_ms"] - r["first_token_ms"]) / r["counts"]["drafts"] for r in rows
    )
    p = [s / steps for s in accepted]
    return {
        "cases": len(rows),
        "steps": int(steps),
        "p1": p[0],
        "p2": p[1],
        "p3": p[2],
        "p4": p[3],
        "step_ms": step,
        "breakeven_k3_ms": step * p[3] / (1 + sum(p)),
        "breakeven_k2_ms": step * (p[2] + p[3]) / (1 + sum(p)),
    }


def stats(base):
    groups = defaultdict(list)
    for key in ("wsstrict", "wsblind", "wsfive", "wsfix"):
        with (base / (key + ".jsonl")).open() as f:
            for r in map(json.loads, f):
                mode = r["mode"]
                if mode not in ("b", "g", "v"):
                    continue
                groups[(key, mode)].append(r)
                if key in ("wsstrict", "wsblind"):
                    groups[("combined", mode)].append(r)
                if key == "wsstrict":
                    groups[(r["case"].split("-")[0], mode)].append(r)
    for (suite, mode), rows in groups.items():
        yield {"suite": suite, "mode": mode, **measure(rows)}


if __name__ == "__main__":
    rows = list(stats(BASE))
    with (ROOT / "frontier.csv").open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 5) if type(v) == float else v for k, v in row.items()}
            )
