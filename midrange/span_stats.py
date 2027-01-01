"""Rebuild the paired long-prompt edit trial from templates and raw replies."""

import hashlib
import json
import math
from itertools import pairwise
from statistics import median

import paired
import source_trials
import span_trial
from probe import check
from report import read, require, streaming
from workload import SIZES


def proposal_width(arm):
    if arm in ("backoff", "backoff8", "hint7"):
        return 7
    if arm in ("span13", "steady13", "byte13"):
        return 13
    return 6


def validate(rows, *, backoff=False):
    files = source_trials.collect()
    require(len(rows) == 54 * len(SIZES), "source proposals")
    it = iter(rows)
    width = max(r["drafts"] for r in rows)
    require(width in ((7, 13) if backoff else (6,)), "source width")
    for size in SIZES:
        for phase, order, slot, mode, task in span_trial.configured(size, files, width):
            key, messages, _, seed, limit, temp, answer, k = task
            row = next(it)
            payload = json.dumps(messages, ensure_ascii=False).encode()
            require(
                row["case"] == span_trial.identity(size, phase, slot, mode, key)
                and row["kind"] == key
                and row["size"] == size
                and row["salt"] == f"proposal-{size}-{slot}"
                and (row["phase"], row["order"], row["slot"], row["mode"])
                == (phase, order, slot, mode)
                and row["sha256"] == hashlib.sha256(payload).hexdigest()
                and row["expected"] == answer
                and (row["seed"], row["limit"], row["temperature"], row["drafts"])
                == (seed, limit, temp, k)
                and row["counts"]["draft_tokens"] == row["counts"]["verified_tokens"]
                and 16384 <= row["input_tokens"] <= 67584
                and (phase != "load" or row["reused"] == 0),
                row["case"],
            )


def receipts(path, rows):
    """Only the flagged greedy calls should have entered the proposal kernel."""
    checks = [list(map(int, line.split())) for line in path.read_text().splitlines()]
    expected = [r for r in rows if r["mode"] == "source" and r["temperature"] == 0]
    require(len(expected) == len(checks) == 75, "proposal counts")
    for (width, calls), row in zip(checks, expected, strict=True):
        require(width == row["drafts"] and calls > 0, row["case"])


def compare(arm, rows, first, total, exact, emitted):
    for size in SIZES:
        data = [x for x in rows if x["phase"] == "edit" and x["size"] == size]
        for left, right in zip(data[::2], data[1::2], strict=True):
            a, b = sorted((left, right), key=lambda r: r["mode"])
            require(a["slot"] != b["slot"] and a["order"] != b["order"], a["case"])
            for key in (
                "sha256",
                "kind",
                "input_tokens",
                "tail_tokens",
                "expected",
                "seed",
                "limit",
                "temperature",
            ):
                require(a[key] == b[key], (key, a["case"]))
            require(
                a["drafts"] == 6 and b["drafts"] == proposal_width(arm),
                a["case"],
            )
            out = {
                "profile": arm,
                "source_width": b["drafts"],
                "size": size,
                "function": a["kind"],
                "input": a["input_tokens"],
                "source_first": int(b["order"] == 0),
                "source_slot": b["slot"],
                "same_reuse": int(a["reused"] == b["reused"]),
                "same_reply": int(
                    a["reply"] == b["reply"] and a["finish"] == b["finish"]
                ),
            }
            for r in (a, b):
                fields = {
                    "reused": r["reused"],
                    "tokens": r["generated"],
                    "first_ms": round(first(r), 3),
                    "total_ms": round(1000 * total([r]), 3),
                    "rounds": int(r["counts"]["drafts"]),
                    "empty_rounds": int(
                        r["counts"]["drafts"] - r["counts"]["accepted_tokens_per_pos_0"]
                    ),
                    "correct": int(exact(r)),
                    "emitted": int(emitted(r)),
                }
                out.update({f"{r['mode']}_{k}": v for k, v in fields.items()})
            yield out


def summary(arm, rows, pairs):
    for size in (*SIZES, 0):
        data = [r for r in pairs if not size or r["size"] == size]
        out = {
            "profile": arm,
            "size": size or "all",
            "pairs": len(data),
            "same_reuse": sum(r["same_reuse"] for r in data),
            "same_reply": sum(r["same_reply"] for r in data),
            "wins": sum(r["source_total_ms"] < r["neural_total_ms"] for r in data),
            "gain": sum(r["source_correct"] > r["neural_correct"] for r in data),
            "loss": sum(r["source_correct"] < r["neural_correct"] for r in data),
        }
        stable = [
            p
            for p in data
            if p["same_reply"]
            and p["same_reuse"]
            and p["neural_tokens"] == p["source_tokens"]
        ]
        out["same_reply_and_reuse"] = len(stable)
        sums = []
        for mode in ("neural", "source"):
            group = [
                r
                for r in rows
                if r["mode"] == mode
                and r["phase"] == "edit"
                and (not size or r["size"] == size)
            ]
            seconds = sum(r[mode + "_total_ms"] for r in data) / 1000
            fields = {
                "code": sum(r[mode + "_correct"] for r in data),
                "reloads": sum(r[mode + "_reused"] == 0 for r in data),
                "first_total_s": round(
                    sum(r[mode + "_first_ms"] for r in data) / 1000, 4
                ),
                "matched_s": round(
                    sum(r[mode + "_total_ms"] for r in stable) / 1000, 4
                ),
                "emitted_wrong": sum(
                    r[mode + "_emitted"] and not r[mode + "_correct"] for r in data
                ),
                "tokens": sum(r[mode + "_tokens"] for r in data),
                "rounds": sum(r[mode + "_rounds"] for r in data),
                "empty_rounds": sum(r[mode + "_empty_rounds"] for r in data),
                "first_ms": round(median(r[mode + "_first_ms"] for r in data), 2),
                "tps": round(streaming(group), 2),
                "seconds": round(seconds, 4),
            }
            out.update({f"{mode}_{k}": v for k, v in fields.items()})
            # Keep repetitions of each function together at all three lengths.
            names = sorted({r["function"] for r in data})
            require(len(names) == 24, arm)
            sums.append(
                [
                    sum(r[mode + "_total_ms"] for r in data if r["function"] == name)
                    for name in names
                ]
            )
        estimate = paired.resample(*sums, seed=span_trial.TRIAL, percentage=True)
        for key, value in zip(("saved_pct", "p025", "p975"), estimate, strict=True):
            out[key] = round(value, 2)
        yield out


def load_fallback(path):
    """Mixed widths require per-position counters instead of width times rounds."""
    rows = read(path, "fallback")
    slots = max(8, proposal_width(path.name))
    budgets = {b["case"]: b for b in switches(path.name, path, rows)}
    previous = 0
    for r in rows:
        label = r["case"]
        chunks, visible, ct = r["chunks"], r["visible_chunks_ms"], r["counts"]
        rounds = ct["drafts"]
        widths = [rounds if i < r["drafts"] else 0 for i in range(slots)]
        if label in budgets:
            for i in range(6, r["drafts"]):
                widths[i] = min(rounds, budgets[label]["lookup_calls"])
        for i, n in enumerate(widths):
            require(ct[f"verified_tokens_per_pos_{i}"] == n, label)
            require(0 <= ct[f"accepted_tokens_per_pos_{i}"] <= n, label)
        require(ct["draft_tokens"] == ct["verified_tokens"] == sum(widths), label)
        require(previous <= r["start"] < r["end"], label)
        previous = r["end"]
        require(abs(1000 * (r["end"] - r["start"]) - r["e2e_ms"]) < 0.001, label)
        require(
            0
            < chunks[0][0]
            == r["first_token_ms"]
            <= r["visible_ms"]
            == visible[0]
            <= visible[-1]
            <= r["e2e_ms"]
            and r["finish"] in ("stop", "length")
            and chunks[-1][1] == r["generated"] <= r["limit"]
            and all(a <= b for a, b in pairwise(visible))
            and all(b[0] >= a[0] and b[1] > a[1] for a, b in pairwise(chunks)),
            label,
        )
        gap = max((b - a for a, b in pairwise(visible)), default=0)
        require(abs(gap - r["max_gap_ms"]) < 0.0001, label)
        if len(chunks) > 1:
            require(math.isclose(streaming([r]), r["decode_tps"]), label)
        require(
            ct["request_prefill_time_seconds_count"] == 1
            and ct["request_prompt_tokens_sum"] == r["input_tokens"]
            and ct["request_prefill_kv_computed_tokens_sum"] + r["reused"]
            == r["input_tokens"]
            and r["cached"] == r["reused"] < r["input_tokens"]
            and r["reused"] >= 0
            and math.isclose(
                1000 * ct["request_prefill_time_seconds_sum"], r["prefill_ms"]
            ),
            label,
        )
        if r["expected"] is not None:
            require(
                r["correct"]
                == (r["finish"] == "stop" and check(r["reply"], r["expected"])),
                label,
            )
    return rows


def switches(arm, path, rows):
    checks = [
        tuple(map(int, r.split()))
        for r in (path / "fallback.check").read_text().splitlines()
    ]
    receipts = [
        tuple(map(int, r.split()))
        for r in (path / "routes.check").read_text().splitlines()
    ]
    enabled = [r for r in rows if r["mode"] == "source" and r["temperature"] == 0]
    for row, (lookups, neural), (width, printed) in zip(
        enabled, checks, receipts, strict=True
    ):
        require(
            width == proposal_width(arm) == row["drafts"]
            and lookups == printed
            and neural >= 0,
            row["case"],
        )
        rounds = int(row["counts"]["drafts"])
        require(0 <= lookups + neural - rounds <= 3, row["case"])
        source_rounds = min(rounds, lookups)
        proposed = width * source_rounds + 6 * (rounds - source_rounds)
        require(proposed == row["counts"]["draft_tokens"], row["case"])
        if neural:
            require(lookups >= 12, row["case"])
        yield {
            "profile": arm,
            "size": row["size"],
            "case": row["case"],
            "stage": row["phase"],
            "rounds": rounds,
            "lookup_calls": lookups,
            "neural_calls": neural,
            "tokens": row["generated"],
            "proposals": proposed,
        }


def matched_rounds(groups, total, exact):
    """Compare launches on the same edits. Never use a changed reply as a speed win."""
    for ref, alt in (
        ("span", "backoff"),
        ("backoff", "span13"),
        ("backoff", "hint7"),
        ("span13", "steady13"),
        ("backoff", "steady13"),
        ("span8", "backoff8"),
        ("backoff", "backoff8"),
        ("backoff8", "byte13"),
        ("steady13", "byte13"),
    ):

        def edits(arm):
            suite = "proposals" if proposal_width(arm) == 6 else "fallback"
            return [r for r in groups.get((arm, suite), ()) if r["phase"] == "edit"]

        a, b = edits(ref), edits(alt)
        if not (a and b):
            continue
        for x, y in zip(a, b, strict=True):
            require(
                all(
                    x[k] == y[k]
                    for k in (
                        "size",
                        "mode",
                        "kind",
                        "order",
                        "slot",
                        "sha256",
                        "input_tokens",
                        "expected",
                        "limit",
                        "seed",
                        "temperature",
                    )
                ),
                x["case"],
            )
            same = (x["reply"], x["finish"]) == (y["reply"], y["finish"])
            same_reuse = x["reused"] == y["reused"]
            same_output = same and x["generated"] == y["generated"]
            record = {
                "reference": ref,
                "candidate": alt,
                "size": x["size"],
                "function": x["kind"],
                "mode": x["mode"],
                "same_reply": int(same),
                "same_reuse": int(same_reuse),
                "matched": int(same_output and same_reuse),
            }
            for role, row in (("a", x), ("b", y)):
                counts = row["counts"]
                record[role + "_correct"] = int(exact(row))
                record[role + "_ms"] = round(1000 * total([row]), 3)
                record[role + "_tokens"] = row["generated"]
                record[role + "_rounds"] = int(counts["drafts"])
                record[role + "_empty"] = int(
                    counts["drafts"] - counts["accepted_tokens_per_pos_0"]
                )
            yield record


def active_files(arm, folder, rows):
    """Match each refresh receipt with its prefix lookup and API result."""
    before = (folder / "states.check").read_text().splitlines()
    after = (folder / "paths.check").read_text().splitlines()
    for r, start, end in zip(rows, before, after, strict=True):
        flag, n, point, hit, mask, pages, intact, moved = map(int, start.split())
        size, mark, found, alive, refreshed = map(int, end.split())
        require(
            r.get("keep_file") == flag == 1
            and size == n == r["input_tokens"]
            and hit == r["reused"]
            and mark == point
            and (
                point == (n - r["tail_tokens"]) // 64 * 64
                if "tail_tokens" in r
                else (
                    arm in ("fast7", "focus-fast", "focus-ready")
                    and n - 2048 < point < n
                    and point % 64 == 0
                )
            )
            and pages == (point - 1) // 576
            and 0 <= intact <= pages
            and mask in range(4)
            and 0 <= moved <= 4
            and (not moved or (hit >= point and mask == 3 and intact == pages))
            and (not found or (0 <= mark - found < 1152 and found % 64 == 0))
            and 0 <= alive <= 2
            and 0 <= refreshed <= 2 * (4 + 68608 // 576)
            and bool(alive) == bool(refreshed),
            r["case"],
        )
        yield {
            "profile": arm,
            "case": r["case"],
            "size": r["size"],
            "file": r["slot"],
            "phase": r["phase"],
            "mode": r["mode"],
            "hit": hit,
            "boundary": point,
            "mask": mask,
            "prior_pages": pages,
            "intact": intact,
            "boundary_blocks_moved": moved,
            "found": found,
            "active": alive,
            "path_blocks_moved": refreshed,
        }


def tables(groups, root, directory, csv_file, first, total, exact, emitted):
    cases, estimates, transitions, audits = [], [], [], []
    for (arm, stem), rows in sorted(groups.items()):
        if stem not in ("proposals", "fallback"):
            continue
        receipts(root / arm / "routes.check", rows)
        if arm == "steady13":
            audits.extend(active_files(arm, root / arm, rows))
        else:
            require(all("keep_file" not in row for row in rows), arm)
        if stem == "fallback":
            transitions.extend(switches(arm, root / arm, rows))
        pairs = list(compare(arm, rows, first, total, exact, emitted))
        cases.extend(pairs)
        estimates.extend(summary(arm, rows, pairs))
    if matched := list(matched_rounds(groups, total, exact)):
        csv_file(directory / "draft_changes.csv", matched)
    if audits:
        csv_file(directory / "draft_files.csv", audits)
    if transitions:
        csv_file(directory / "fallback.csv", transitions)
    if cases:
        csv_file(directory / "proposal_pairs.csv", cases)
        csv_file(directory / "proposal_summary.csv", estimates)
