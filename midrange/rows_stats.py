"""Reconcile single-stream prompt data with projection and MLP receipts."""

import itertools
import math
from statistics import median

import rows_trial
from report import require
from workload import SIZES, question


def validate(rows, inputs, recover):
    openings = {}
    for r, info in zip(rows, rows_trial.plan(), strict=True):
        case = r["case"]
        require(all(r[k] == v for k, v in info.items()) and r["drafts"] == 4, case)
        if r["kind"] == "open":
            require(r["input_tokens"] == r["size"] and r["reused"] == 0, case)
            text, keys = recover(r["trial"], r["size"], r["lines"], r["sha256"])
            openings[r["salt"]] = r["lines"], text, keys
        else:
            lines, text, keys = openings[r["salt"]]
            require(r["lines"] == lines and 0 <= r["reused"] < r["input_tokens"], case)
        label = r["label"]
        inputs(r, text + question(label), keys[label], 24, 0, rows_trial.SEED)
        require(
            r["correct"]
            == (r["finish"] == "stop" and r["reply"].strip() == keys[label]),
            case,
        )


def receipts(file, rows):
    events = file.read_text().splitlines()
    counts = {r["serial"]: [] for r in rows}
    last = 0
    for a, b in zip(events[::2], events[1::2], strict=True):
        ia, label, op, group, *eps = a.split()
        ib, lbl, mlp, n, *more = b.split()
        i = int(ia)
        require(
            ia == ib
            and 1 <= i <= len(rows)
            and i >= last
            and label == lbl == rows[i - 1]["variant"]
            and op == "projection"
            and mlp == "mlp"
            and group == n
            and 128 < int(n) <= 4096
            and len(eps) == len(more) == 2,
            (file, a, b),
        )
        errors = [float(x) for x in eps + more]
        require(all(math.isfinite(x) and x >= 0 for x in errors), a)
        require(max(errors[::2]) < 0.025 if label == "audit" else not any(errors), b)
        counts[i].append((int(n), *errors))
        last = i
    for row in rows:
        calls = counts[row["serial"]]
        n = sum(t[0] for t in calls)
        new = row["input_tokens"] - row["reused"]
        require(
            n <= new and (row["kind"] != "open" or 0 <= new - n <= 128), row["case"]
        )
        yield {
            "serial": row["serial"],
            "case": row["case"],
            "mode": row["variant"],
            "kind": row["kind"],
            "size": row["size"],
            "input_tokens": row["input_tokens"],
            "reused": row["reused"],
            "groups": len(calls),
            "eligible_rows": n,
            "used_rows_per_op": 16 * len(calls) if row["variant"] == "tail" else n,
            "projection_rel": max((x[1] for x in calls), default=0.0),
            "mlp_rel": max((x[3] for x in calls), default=0.0),
            "correct": int(row["correct"]),
            "prefill_ms": row["prefill_ms"],
            "first_ms": round(row["visible_ms"] + row["hint_ms"], 4),
        }


def pairs(rows):
    for block, g in itertools.groupby(rows, lambda r: r["block"]):
        group = list(g)
        if block == 0:
            continue
        for x, y in zip(group[:2], group[2:], strict=True):
            a, b = sorted((x, y), key=lambda r: r["variant"])
            require(
                a["variant"] == "full"
                and b["variant"] == "tail"
                and a["salt"] != b["salt"]
                and all(
                    a[k] == b[k]
                    for k in (
                        "size",
                        "kind",
                        "sha256",
                        "input_tokens",
                        "expected",
                        "limit",
                        "temperature",
                        "seed",
                    )
                ),
                block,
            )

            def first(r):
                return r["visible_ms"] + r["hint_ms"]

            yield {
                "block": block,
                "size": a["size"],
                "kind": a["kind"],
                "first": x["variant"],
                "same_reply": int(
                    (a["reply"], a["finish"]) == (b["reply"], b["finish"])
                ),
                "same_reuse": int(a["reused"] == b["reused"]),
                **{
                    f"{mode}_{k}": value
                    for mode, r in (("full", a), ("tail", b))
                    for k, value in (
                        ("correct", int(r["correct"])),
                        ("prefill_ms", r["prefill_ms"]),
                        ("first_ms", round(first(r), 4)),
                    )
                },
                "saved_ms": round(first(a) - first(b), 4),
            }


def summary(paired):
    for n in (*SIZES, 0):
        for kind in ("open", "follow"):
            selected = [
                r for r in paired if (not n or r["size"] == n) and r["kind"] == kind
            ]
            k = len(selected)
            require(
                k == (4 if n else 12)
                and sum(r["first"] == "tail" for r in selected) == k // 2,
                (n, kind),
            )
            before, after = [
                sum(r[mode + "_first_ms"] for r in selected)
                for mode in ("full", "tail")
            ]
            yield {
                "size": n or "all",
                "kind": kind,
                "pairs": k,
                **{
                    name: sum(r[name] for r in selected)
                    for name in (
                        "same_reply",
                        "same_reuse",
                        "full_correct",
                        "tail_correct",
                    )
                },
                "faster": sum(r["saved_ms"] > 0 for r in selected),
                "full_first_s": round(before / 1000, 4),
                "tail_first_s": round(after / 1000, 4),
                "saved_pct": round(100 * (1 - after / before), 3),
                "median_paired_ms": round(median(r["saved_ms"] for r in selected), 3),
            }
