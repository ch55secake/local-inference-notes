"""Check transitions between two CLI modes against their engine receipts."""

import itertools
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import board
import edit_cases
import elapsed
import mixed_commands as trial
import preload_stats
import recheck_trial
import repeat_query
import replay_tail
import rotation_trial
import source_trials
import span_stats
from report import require


def verify_worker(folder):
    arm = {
        "pool90": "pool90",
        "head2": "head2",
        "arrange": "pool90",
        "joined": "pool90",
        "room90": "pool90",
        "follow90": "follow90",
        "turn90": "turn90",
        "prior90": "prior90",
        "alignend": "turn90",
        "alignsafe": "prior90",
        "alignkey": "alignkey",
        "alignwrite": "alignwrite",
        "return90": "prior90",
        "return91": "return91",
        "turn91": "turn91",
        "fixedbase": "pool90",
        "fixedfile": "follow90",
        "fixedturn": "turn90",
        "signature": "pool90",
        "room88": "focus-ready",
        "roomstep": "laststep",
        "laststep": "laststep",
        "recheck": "recheck",
    }.get(folder.parent.name, "focus-ready")
    expected = json.loads(
        (Path(__file__).resolve().parent / "snapshots/manifests.json").read_text()
    )[arm]
    require(
        (folder.parent / "manifest.txt").read_text().strip()
        == expected + "  SHA256SUMS",
        folder,
    )


def read(folder, *, partial=False, rotated=False):
    verify_worker(folder)
    inputs = source_trials.collect()
    changes = list(edit_cases.cases())
    rows = list(map(json.loads, (folder / "commands.jsonl").read_text().splitlines()))
    routes = iter((folder / "routes.check").read_text().splitlines())
    switches = iter((folder / "fallback.check").read_text().splitlines())
    checks = elapsed.read_checks(folder / "client-gaps.txt", require)
    parsed = []
    end = 0
    design = list(rotation_trial.plan() if rotated else trial.schedule())
    if partial:
        require(len(rows) == 37 and len(checks) == 38, folder)
        pending = checks.pop()
        require(pending.case == design[len(rows)]["case"], folder)
        design = design[: len(rows)]
    for row, spec, gate in zip(rows, design, checks, strict=True):
        case = spec["case"]
        require(all(row[k] == v for k, v in spec.items()), case)
        archive = source_trials.archive(spec["size"], inputs)
        if rotated and spec["slot"]:
            archive = rotation_trial.reorder(archive)
        payload, edit, expected = trial.inputs(spec, archive, changes)
        request = trial.score(spec, row, expected)
        require(
            row["file_sha256"] == trial.digest(archive)
            and row["prompt_sha256"] == trial.digest(payload)
            and row["instruction"] == edit
            and end <= row["checked"] <= gate.start
            and gate.start + gate.seconds <= row["begin"] + 1e-5
            and gate.case == case
            and row["begin"] < row["end"],
            case,
        )
        end = row["end"]
        duration = end - row["begin"]
        require(
            16384 <= request["input"] <= 67584
            and 0 <= request["reused"] < request["input"]
            and (spec["turn"] != 0 or request["reused"] == 0)
            and 0
            <= request["first_token_ms"]
            <= request["first_text_ms"]
            <= 1000 * request["client_s"] + 1
            and request["client_s"] <= duration + 0.001,
            case,
        )
        count = neural = 0
        if edit is not None:
            width, count = map(int, next(routes).split())
            lookups, neural = map(int, next(switches).split())
            require(
                width == 13
                and count == lookups > 0
                and neural >= 0
                and (not neural or count >= 12)
                and payload not in archive
                and expected not in archive,
                case,
            )
        parsed.append(
            {
                **spec,
                "query": payload if not edit else changes[spec["task"]]["id"],
                "expected": expected,
                "lookups": count,
                "fallback": neural,
                **request,
                "command_s": round(duration, 6),
                "checks_s": round(row["begin"] - row["checked"], 6),
            }
        )
    require(next(routes, None) is None and next(switches, None) is None, "extra drafts")
    if partial:
        samples = board.samples(folder / "mixed.gpu", require)
        case, status, stamp = (folder / "hold.txt").read_text().split()
        stamp = datetime.fromisoformat(stamp).replace(tzinfo=UTC).timestamp()
        stop, cause = (folder / "cause.txt").read_text().strip().split(" ", 1)
        cutoff = datetime.fromisoformat(stop).replace(tzinfo=UTC).timestamp()
        require(
            case == pending.case
            and status == "hold"
            and cause == "CPU at 90°C reached the 90°C test cutoff"
            and end <= pending.start
            and abs(
                stamp
                - samples[0][0]
                - (pending.start + pending.seconds - rows[0]["checked"])
            )
            < 2
            and 0 < cutoff - stamp <= 6
            and cutoff <= samples[-1][0],
            folder,
        )
    else:
        samples = board.samples(folder / "stage.gpu", require)
        require(
            abs((samples[-1][0] - samples[0][0]) - (end - rows[0]["checked"])) < 2,
            "command clock",
        )
    audit = [
        {
            **r,
            "input_tokens": r["input"],
            "keep_file": 1,
            "mode": r["role"],
            "phase": r["turn"],
        }
        for r in parsed
    ]
    receipts = span_stats.active_files("focus-ready", folder, audit)
    for r, receipt in zip(parsed, receipts, strict=True):
        yield {**r, "boundary": receipt["boundary"], "active": receipt["active"]}


def pairs(observations):
    for i, g in itertools.groupby(observations, lambda r: r["task"]):
        group = list(g)
        for role in ("query", "edit"):
            x, y = (r for r in group if r["role"] == role)
            require(
                x["turn"] % 2 == 0
                and y["turn"] == x["turn"] + 1
                and x["slot"] != y["slot"]
                and x["input"] == y["input"]
                and x["expected"] == y["expected"],
                x["case"],
            )
            yield {
                "size": x["size"],
                "task": i,
                "role": role,
                "first_pair": int(x["turn"] == 0),
                "same_reply": int(
                    (x["reply"], x["finish"]) == (y["reply"], y["finish"])
                ),
                **{
                    key + "_" + field: r[field]
                    for key, r in (("first", x), ("second", y))
                    for field in (
                        "input",
                        "reused",
                        "first_text_ms",
                        "command_s",
                        "exact",
                    )
                },
            }


def summary(rows, *, rotated=False):
    for n in (65536,) if rotated else (*trial.SIZES, 0):
        for phase in ("cold", "switch"):
            group = [
                r
                for r in rows
                if (not n or r["size"] == n) and ((r["turn"] == 0) == (phase == "cold"))
            ]
            require(
                len(group) == (2 if phase == "cold" else 14) * (1 if n else 3), phase
            )
            yield {
                "size": n or "all",
                "stage": phase,
                "commands": len(group),
                "hits": sum(r["reused"] > 0 for r in group),
                "min_reused": min(r["reused"] for r in group),
                "median_first_ms": median(r["first_text_ms"] for r in group),
                "slowest_first_ms": max(r["first_text_ms"] for r in group),
                "total_s": round(sum(r["command_s"] for r in group), 4),
                "checks_s": round(sum(r["checks_s"] for r in group), 4),
                **{
                    role + "_exact": sum(r["exact"] for r in group if r["role"] == role)
                    for role in ("query", "edit")
                },
            }


def compare_cut(folder, full):
    """Account for every reply before the cutoff without counting it twice."""
    for x, y in zip(read(folder, partial=True), full[:37], strict=True):
        require(
            all(x[k] == y[k] for k in ("case", "input", "expected", "query")), x["case"]
        )
        yield {
            "case": x["case"],
            "role": x["role"],
            "size": x["size"],
            "old_reused": x["reused"],
            "new_reused": y["reused"],
            "old_exact": x["exact"],
            "new_exact": y["exact"],
            "same_reply": int((x["reply"], x["finish"]) == (y["reply"], y["finish"])),
        }


def repeats(folder, *, size=None):
    verify_worker(folder)
    files = source_trials.collect()
    archive = source_trials.archive(size or 32768, files)
    if size is None:
        design = repeat_query.design()
        inputs = trial.inputs
    else:
        archives = {n: source_trials.archive(n, files) for n in trial.SIZES}
        design = (s for s in recheck_trial.plan(archives) if s["size"] == size)
        inputs = recheck_trial.inputs
    changes = list(edit_cases.cases())
    raw = list(map(json.loads, (folder / "commands.jsonl").read_text().splitlines()))
    waits = elapsed.read_checks(folder / "client-gaps.txt", require)
    end = 0
    audit = []
    parsed = []
    for row, spec, gate in zip(raw, design, waits, strict=True):
        case = spec["case"]
        require(all(spec[k] == row[k] for k in spec), case)
        payload, instruction, expected = inputs(row, archive, changes)
        r = repeat_query.score(row, row, expected)
        status, seconds, n, hits = preload_stats.preloaded(row["stderr"])
        require(
            row["file_sha256"] == trial.digest(archive)
            and row["prompt_sha256"] == trial.digest(payload)
            and row["instruction"] == instruction
            and gate.case == case
            and end <= row["checked"] <= gate.start
            and gate.start + gate.seconds <= row["begin"] + 1e-5
            and row["begin"] < row["end"]
            and r["client_s"] <= row["end"] - row["begin"] + 0.001
            and 0
            <= r["first_token_ms"]
            <= r["first_text_ms"]
            <= r["client_s"] * 1000 + 1
            and 0 <= r["reused"] < r["input"]
            and (row["turn"] or row["preload"] or r["reused"] == 0),
            case,
        )
        end = row["end"]
        stamp = {**spec, "keep_file": 1, "phase": row["turn"], "mode": row["role"]}
        if row["preload"]:
            require(
                status == "completed"
                and hits == 0
                and 0 < seconds < end - row["begin"],
                case,
            )
            audit.append({**stamp, "input_tokens": n, "reused": hits})
        else:
            require(status == "off", case)
        audit.append({**stamp, "input_tokens": r["input"], "reused": r["reused"]})
        parsed.append(
            {
                **spec,
                "subject": spec["subject"]
                if size
                else ("edit" if instruction else ("book", "suffix")[row["task"]]),
                **r,
                "expected": expected,
                "preload_s": seconds,
                "command_s": round(end - row["begin"], 6),
            }
        )
    require(
        len(list(span_stats.active_files("focus-ready", folder, audit))) == len(audit),
        folder,
    )
    samples = board.samples(folder / "stage.gpu", require)
    require(abs(samples[-1][0] - samples[0][0] - end + raw[0]["checked"]) < 2, folder)
    routes = (folder / "routes.check").read_text().splitlines()
    switches = (folder / "fallback.check").read_text().splitlines()
    require(len(routes) == sum(bool(r["role"] == "edit") for r in parsed) == 2, folder)
    if size:
        receipts = (folder / "limits.check").read_text().splitlines()
        for line, r in zip(receipts, (s for s in parsed if s["replay"]), strict=True):
            length, suffix, upper, hit = map(int, line.split())
            require(
                length == r["input"]
                and upper == replay_tail.ceiling(length, suffix)
                and hit == r["reused"] <= upper,
                r["case"],
            )
            r["ceiling"] = upper
        for r in parsed:
            r.setdefault("ceiling", "")
    for route, fallback in zip(routes, switches, strict=True):
        width, count = map(int, route.split())
        lookups, neural = map(int, fallback.split())
        require(width == 13 and count == lookups > 0 and neural >= 0, folder)
    yield from parsed


def pool_comparison(left, right, *, rotated=False):
    """Count all complete requests, including any misses and changed answers."""
    require(
        len(left) == len(right) == (16 if rotated else 48), "two complete command runs"
    )
    for a, b in zip(left, right, strict=True):
        require(
            all(
                a[k] == b[k]
                for k in (
                    "case",
                    "size",
                    "turn",
                    "group",
                    "role",
                    "task",
                    "input",
                    "expected",
                    "query",
                )
            ),
            a["case"],
        )
        yield {
            "case": a["case"],
            "size": a["size"],
            "turn": a["turn"],
            "role": a["role"],
            "same_reply": int((a["reply"], a["finish"]) == (b["reply"], b["finish"])),
            **{
                name + "_" + field: r[field]
                for name, r in (("base", a), ("more", b))
                for field in (
                    "reused",
                    "first_text_ms",
                    "command_s",
                    "checks_s",
                    "exact",
                    "output",
                    "finish",
                    "active",
                )
            },
        }


def pool_summary(pairs, *, rotated=False):
    for size in (65536,) if rotated else (*trial.SIZES, 0):
        block = [p for p in pairs if not size or p["size"] == size]
        require(len(block) == (16 if size else 48), size)
        for label in ("base", "more"):
            opens = [p for p in block if not p["turn"]]
            returns = [p for p in block if p["turn"]]

            def value(p, key, label=label):
                return p[label + "_" + key]

            yield {
                "size": size or "all",
                "fraction": 0.88 if label == "base" else 0.90,
                "commands": len(block),
                "returns": len(returns),
                "reloads": sum(value(p, "reused") == 0 for p in returns),
                "both_saved": sum(value(p, "active") == 2 for p in returns),
                "open_s": round(sum(value(p, "command_s") for p in opens), 4),
                "returns_s": round(sum(value(p, "command_s") for p in returns), 4),
                "all_commands_s": round(sum(value(p, "command_s") for p in block), 4),
                "cooling_and_checks_s": round(
                    sum(value(p, "checks_s") for p in block), 4
                ),
                "slowest_return_ms": max(value(p, "first_text_ms") for p in returns),
                "same_replies": sum(p["same_reply"] for p in block),
                "questions_correct": sum(
                    value(p, "exact") for p in block if p["role"] == "query"
                ),
                "edits_exact": sum(
                    value(p, "exact") for p in block if p["role"] == "edit"
                ),
            }


def recheck_pairs(rows):
    reference = {r["task"]: r for r in rows if r["mode"] == "cold"}
    require(
        len(rows) == 64 and len(reference) == 12, "expected independent cold readings"
    )
    for opener in ("edit", "preload"):
        paired = {
            (r["mode"], r["task"]): r
            for r in rows
            if r["opener"] == opener and r["turn"]
        }
        require(len(paired) == 24, opener)
        for i, cold in reference.items():
            a, b = paired["normal", i], paired["aligned", i]
            require(
                all(
                    cold[k] == a[k] == b[k]
                    for k in (
                        "path",
                        "subject",
                        "input",
                        "expected",
                        "size",
                        "task",
                        "novel",
                    )
                ),
                cold["case"],
            )
            yield {
                "size": cold["size"],
                "opener": opener,
                "task": i,
                "novel": cold["novel"],
                "path": cold["path"],
                "subject": cold["subject"],
                "expected": cold["expected"],
                "input": cold["input"],
                "ceiling": b["ceiling"],
                **{
                    f"{kind}_{field}": r[field]
                    for kind, r in (("cold", cold), ("normal", a), ("aligned", b))
                    for field in (
                        "reused",
                        "reply",
                        "finish",
                        "exact",
                        "first_text_ms",
                        "command_s",
                    )
                },
                **{
                    kind + "_agrees": int(
                        (r["reply"], r["finish"]) == (cold["reply"], cold["finish"])
                    )
                    for kind, r in (("normal", a), ("aligned", b))
                },
            }


def recheck_summary(pairs):
    for n in (*sorted({r["size"] for r in pairs}), 0):
        for subset in ("previous", "new", "all"):
            group = [
                r
                for r in pairs
                if (not n or r["size"] == n)
                and (subset == "all" or r["novel"] == (subset == "new"))
            ]
            for mode in ("cold", "normal", "aligned"):
                # Each cold answer serves two comparisons. Count the cold command once.
                arm = [r for r in group if r["opener"] == "edit" or mode != "cold"]
                label = mode + "_"
                yield {
                    "size": n or "all",
                    "subset": subset,
                    "mode": mode,
                    "questions": len(arm),
                    "agrees_with_cold": ""
                    if mode == "cold"
                    else sum(r[label + "agrees"] for r in arm),
                    "correct": sum(r[label + "exact"] for r in arm),
                    "hits": sum(bool(r[label + "reused"]) for r in arm),
                    "median_reused": median(r[label + "reused"] for r in arm),
                    "median_first_ms": median(r[label + "first_text_ms"] for r in arm),
                    "commands_s": round(sum(r[label + "command_s"] for r in arm), 4),
                }


def final_refresh(folder, commands):
    """Identify which late prefill calls could refresh a cached attachment."""
    entries = [
        list(map(int, line.split()))
        for line in (folder / "final.check").read_text().splitlines()
    ]
    require(entries, folder)
    previous = 0
    for index, tokens, left, count, moved, free in entries:
        require(1 <= index <= len(commands) and previous <= index, folder)
        previous = index
        command = commands[index - 1]
        require(
            tokens == command["input"]
            and 0 < left < 1024
            and 0 < count <= 2
            and 0 <= moved <= min(free, 2 * (4 + 68608 // 576)),
            command["case"],
        )
        yield {
            "case": command["case"],
            "size": command["size"],
            "tokens": tokens,
            "remaining": left,
            "paths": count,
            "moved": moved,
            "free": free,
        }
