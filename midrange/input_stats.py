"""Reconstruct the CPU and full-service prompt encoding comparisons."""

import json
from hashlib import sha256
from statistics import median

import input_trial
import token_trial
from report import require
from text_blocks import BACKEND


def check(rows):
    for row, (task, turns, _, answer) in zip(rows, input_trial.schedule(), strict=True):
        require(all(row[k] == v for k, v in task.items()), row["case"])
        data = json.dumps(turns, ensure_ascii=False).encode()
        require(
            row["sha256"] == sha256(data).hexdigest()
            and row["expected"] == answer
            and row["seed"] == 751
            and row["temperature"] == 0
            and row["drafts"] == 4
            and row["limit"] == 24
            and ("tail_tokens" in row) == (len(turns) == 1)
            and (row["index"] > 0 or row["reused"] == 0)
            and abs(row["input_tokens"] - row["size"]) < 2048,
            row["case"],
        )


def cpu(path, source_rows):
    head, *rows = map(json.loads, path.read_text().splitlines())
    require(head["backend"] == BACKEND and head["fallback_tests"] == 4, head)
    require(
        head["exact_boundary_tests"] == len(list(token_trial.boundaries())) == 100, head
    )
    for item, ref in zip(rows, source_rows, strict=True):
        require(
            item["case"] == ref["case"]
            and item["sha256"] == ref["sha256"]
            and item["tokens"] == ref["input_tokens"]
            and item["same_ids"] is True
            and min(item["hits"], item["misses"]) >= 0
            and min(item["whole_ms"], item["cached_ms"]) > 0,
            item["case"],
        )
    for n in input_trial.SIZES:
        first, *rest = [row for row in rows if row["case"].startswith(f"{n}-")]
        require(len(rest) == 8, n)
        yield {
            "size": n,
            "tokens": first["tokens"],
            "cases": 1 + len(rest),
            "same_ids": 1 + sum(r["same_ids"] for r in rest),
            "first_whole_ms": round(first["whole_ms"], 3),
            "first_cached_ms": round(first["cached_ms"], 3),
            "later_whole_ms": round(median(r["whole_ms"] for r in rest), 3),
            "later_cached_ms": round(median(r["cached_ms"] for r in rest), 3),
            "hits": sum(r["hits"] for r in rest),
            "misses": sum(r["misses"] for r in rest),
        }


def pairs(rows):
    for n in input_trial.SIZES:
        for i in range(1, 17):
            a, b = sorted(
                (r for r in rows if r["size"] == n and r["index"] == i),
                key=lambda r: r["use_blocks"],
            )
            require(not a["use_blocks"] and b["use_blocks"], (n, i))
            require(
                a["sha256"] == b["sha256"] and a["input_tokens"] == b["input_tokens"],
                (n, i),
            )
            yield a, b


def compare(groups, first, total):
    for (arm, stem), rows in sorted(groups.items()):
        if stem != "inputs":
            continue
        paired = list(pairs(rows))
        for n in (*input_trial.SIZES, 0):
            for task in ("single", "chat", "both"):
                chosen = [
                    (a, b)
                    for a, b in paired
                    if (not n or a["size"] == n)
                    and (task == "both" or a["kind"] == task)
                ]
                a, b = zip(*chosen, strict=True)
                eq = [(x, y) for x, y in chosen if x["reused"] == y["reused"]]
                public = {
                    "profile": arm,
                    "size": n or "pooled",
                    "task": task,
                    "pairs": len(chosen),
                    "same_reuse": len(eq),
                    "same_text": sum(x["reply"] == y["reply"] for x, y in chosen),
                    "whole_correct": sum(x["correct"] for x in a),
                    "cached_correct": sum(y["correct"] for y in b),
                    "faster": sum(first(y) < first(x) for x, y in chosen),
                    "whole_first_ms": round(median(map(first, a)), 3),
                    "cached_first_ms": round(median(map(first, b)), 3),
                    "median_saved_ms": round(
                        median(first(x) - first(y) for x, y in chosen), 3
                    ),
                    "same_reuse_saved_ms": round(
                        median(first(x) - first(y) for x, y in eq), 3
                    )
                    if eq
                    else "",
                    "whole_prefill_ms": round(median(x["prefill_ms"] for x in a), 3),
                    "cached_prefill_ms": round(median(y["prefill_ms"] for y in b), 3),
                    "whole_total_s": round(total(a), 3),
                    "cached_total_s": round(total(b), 3),
                    "first_saved_pct": round(
                        100 * (1 - sum(map(first, b)) / sum(map(first, a))), 3
                    ),
                    "total_saved_pct": round(100 * (1 - total(b) / total(a)), 3),
                }
                yield public


def factors(groups, first, total):
    """Compare both server calculations and both CPU modes on the same prompts."""
    controls = list(pairs(groups["memo", "inputs"]))
    new = list(pairs(groups["followup", "inputs"]))
    cells = {"full": [], "text": [], "attention": [], "both": []}
    for (a, b), (c, d) in zip(controls, new, strict=True):
        require(len({r["sha256"] for r in (a, b, c, d)}) == 1, a["case"])
        require(len({r["input_tokens"] for r in (a, b, c, d)}) == 1, a["case"])
        for arm, row in zip(cells.values(), (a, b, c, d), strict=True):
            arm.append(row)
    for n in (*input_trial.SIZES, 0):
        for arm, items in cells.items():
            group = [r for r in items if not n or r["size"] == n]
            base = [r for r in cells["full"] if not n or r["size"] == n]
            joined = list(zip(base, group, strict=True))
            same = [(x, y) for x, y in joined if x["reused"] == y["reused"]]
            yield {
                "size": n or "pooled",
                "mode": arm,
                "cases": len(group),
                "median_first_ms": round(median(map(first, group)), 3),
                "median_prefill_ms": round(median(x["prefill_ms"] for x in group), 3),
                "sum_first_s": round(sum(map(first, group)) / 1000, 3),
                "all_s": round(total(group), 3),
                "earlier": sum(first(y) < first(x) for x, y in joined),
                "correct": sum(x["correct"] for x in group),
                "same_text": sum(x["reply"] == y["reply"] for x, y in joined),
                "same_reuse": len(same),
                "same_reuse_gain_ms": round(
                    median(first(x) - first(y) for x, y in same), 3
                )
                if same
                else "",
                "first_saved_pct": round(
                    100 * (1 - sum(map(first, group)) / sum(map(first, base))), 3
                ),
                "total_saved_pct": round(100 * (1 - total(group) / total(base)), 3),
            }


def by_miss(groups, first):
    """Group new prompt positions at the boundaries tested in the kernel sweep."""
    old, new = [list(pairs(groups[tag, "inputs"])) for tag in ("memo", "followup")]
    for enabled in (0, 1):
        cases = []
        for a, b in zip(old, new, strict=True):
            x, y = a[enabled], b[enabled]
            require(
                x["sha256"] == y["sha256"] and x["input_tokens"] == y["input_tokens"],
                x["case"],
            )
            if x["reused"] == y["reused"]:
                cases.append((x, y, x["input_tokens"] - x["reused"]))
        for lo, hi in ((10, 64), (65, 128), (129, 67584)):
            rows = [(x, y, n) for x, y, n in cases if lo <= n <= hi]
            if not rows:
                continue
            yield {
                "text_cache": enabled,
                "band": f"{lo}-{hi}",
                "pairs": len(rows),
                "min_new": min(n for _, _, n in rows),
                "max_new": max(n for _, _, n in rows),
                "faster": sum(first(y) < first(x) for x, y, _ in rows),
                "same_text": sum(x["reply"] == y["reply"] for x, y, _ in rows),
                "median_first_saved_ms": round(
                    median(first(x) - first(y) for x, y, _ in rows), 3
                ),
                "median_prefill_saved_ms": round(
                    median(x["prefill_ms"] - y["prefill_ms"] for x, y, _ in rows), 3
                ),
            }
