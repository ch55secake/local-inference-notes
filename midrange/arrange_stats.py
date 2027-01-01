"""Reconstruct each attachment and check the two fixed layout schedules."""

import json
from statistics import median

import arrange_trial as trial
import board
import elapsed
import mixed_commands as mixed
import mixed_stats
import repeat_query
import source_trials
import span_stats
from report import require


def check_clock(folder, start, end):
    """The GPU sampler also covers Python startup and building the task list."""
    samples = board.samples(folder / "stage.gpu", require)
    prime = json.loads((folder.parent / "clock.json").read_text())
    require([r["case"] for r in prime] == ["0", "1"], folder)
    offsets = [r["epoch"] - r["start"] for r in prime]
    require(max(offsets) - min(offsets) < 0.01, folder)
    gates = (folder / "client-gaps.txt").read_text().splitlines()[:2]
    for row, line in zip(prime, gates, strict=True):
        *_, duration, timestamp = line.split()
        require(
            float(timestamp) + float(duration) <= row["start"] + 1e-5 < row["end"],
            folder,
        )
    delta = median(offsets)
    capture = samples[0][0] - delta
    require(
        prime[0]["end"] <= prime[1]["start"]
        and prime[1]["end"] <= capture + 0.1
        and capture <= start + 0.5
        and abs(samples[-1][0] - delta - end) < 1,
        (folder, capture, start, end, samples[-1][0] - delta),
    )


def commands(folder, *, plan=trial.plan, count=90):
    mixed_stats.verify_worker(folder)
    files = source_trials.collect()
    captured = (folder / "commands.jsonl").read_text().splitlines()
    guards = elapsed.read_checks(folder / "client-gaps.txt", require)
    require(len(captured) == count, folder)
    require(
        all(
            not (folder / name).read_bytes()
            for name in ("routes.check", "fallback.check")
        ),
        folder,
    )
    parsed = []
    last = 0
    for raw, guard, item in zip(captured, guards, plan(files), strict=True):
        row = json.loads(raw)
        spec, archive, prompt, expected = item
        case = spec["case"]
        require(
            all(spec[k] == row[k] for k in spec)
            and guard.case == case
            and row["file_sha256"] == mixed.digest(archive)
            and row["prompt_sha256"] == mixed.digest(prompt)
            and row["instruction"] is None
            and last <= row["file_written_from"] <= row["checked"] <= guard.start
            and guard.start + guard.seconds <= row["begin"] + 1e-5
            and row["begin"] < row["end"],
            case,
        )
        last = row["end"]
        result = repeat_query.score(spec, row, expected)
        command = row["end"] - row["begin"]
        require(
            16384 <= result["input"] <= 67584
            and 0 <= result["reused"] < result["input"]
            and (spec["turn"] or result["reused"] == 0)
            and 0
            <= result["first_token_ms"]
            <= result["first_text_ms"]
            <= result["client_s"] * 1000 + 1
            and result["client_s"] <= command + 0.001,
            case,
        )
        parsed.append(
            {
                **spec,
                **result,
                "expected": expected,
                "command_s": round(command, 6),
                "checks_s": round(row["begin"] - row["checked"], 6),
                "write_s": round(row["checked"] - row["file_written_from"], 6),
            }
        )
    check_clock(folder, json.loads(captured[0])["file_written_from"], last)
    audit = [
        {
            **r,
            "input_tokens": r["input"],
            "keep_file": 1,
            "phase": r.get("phase", r["turn"]),
            "mode": r.get("mode", "query"),
        }
        for r in parsed
    ]
    for r, info in zip(
        parsed, span_stats.active_files("focus-ready", folder, audit), strict=True
    ):
        yield {**r, "boundary": info["boundary"], "intact": info["intact"]}


def joined_commands(folder):
    return commands(folder, plan=lambda files: trial.plan(files, joined=True))


def pairs(rows, *, joined=False):
    def key(r):
        return (r["size"], r["turn"])

    left_mode, right_mode = ("active", "indexed") if joined else ("original", "active")
    labels = ("tail", "indexed") if joined else ("original", "tail")
    variants = {key(r): r for r in rows if r["mode"] == right_mode}
    require(len(variants) == 45, "layout comparison")
    for left in rows:
        if left["mode"] != left_mode:
            continue
        right = variants.pop(key(left))
        out = {
            name: left[name]
            for name in (
                "size",
                "turn",
                "phase",
                "task",
                "path",
                "subject",
                "active",
                "expected",
            )
        }
        require(all(value == right[k] for k, value in out.items()), left["case"])
        if joined:
            require(
                left["first_change"] == right["first_change"]
                and left["characters"] < right["characters"]
                and left["input"] < right["input"],
                left["case"],
            )
            out.update(
                tail_characters=left["characters"],
                indexed_characters=right["characters"],
            )
        else:
            require(left["characters"] == right["characters"], left["case"])
            out["characters"] = left["characters"]
        yield {
            **out,
            "same_reply": int(
                (left["reply"], left["finish"]) == (right["reply"], right["finish"])
            ),
            **{
                f"{label}_{name}": r[name]
                for label, r in zip(labels, (left, right), strict=True)
                for name in (
                    "first_change",
                    "input",
                    "reused",
                    "first_text_ms",
                    "command_s",
                    "checks_s",
                    "reply",
                    "finish",
                    "exact",
                )
            },
        }
    require(not variants, "unpaired layouts")


def summary(paired, *, joined=False):
    methods = ("tail", "indexed") if joined else ("original", "tail")
    for size in (*mixed.SIZES, 0):
        block = [r for r in paired if not size or r["size"] == size]
        for subset, rows in (
            ("planned", [r for r in block if r["phase"] == "edit" and r["active"]]),
            ("other", [r for r in block if r["phase"] == "edit" and not r["active"]]),
            ("first", [r for r in block if not r["turn"]]),
            ("repeat", [r for r in block if r["turn"] and r["phase"] != "edit"]),
            ("all", block),
        ):
            for method in methods:

                def field(k, method=method, rows=rows):
                    return [r[f"{method}_{k}"] for r in rows]

                yield {
                    "size": size or "all",
                    "subset": subset,
                    "method": method,
                    "commands": len(rows),
                    "correct": sum(field("exact")),
                    "same_reply": sum(r["same_reply"] for r in rows),
                    "misses": field("reused").count(0),
                    "median_reused": median(field("reused")),
                    "median_first_ms": median(field("first_text_ms")),
                    "slowest_first_ms": max(field("first_text_ms")),
                    "command_s": round(sum(field("command_s")), 4),
                    "checks_s": round(sum(field("checks_s")), 4),
                }


def repeat(original, second):
    """The unindexed moved controls in two separately primed workers."""

    def controls(rows):
        return {(r["size"], r["turn"]): r for r in rows if r["mode"] == "active"}

    left, right = controls(original), controls(second)
    require(len(left) == 45 and left.keys() == right.keys(), "moved controls")
    for key, a in left.items():
        b = right[key]
        require(
            all(
                a[k] == b[k]
                for k in (
                    "task",
                    "path",
                    "expected",
                    "characters",
                    "phase",
                    "first_change",
                    "input",
                )
            ),
            a["case"],
        )
        yield {
            "size": key[0],
            "turn": key[1],
            "phase": a["phase"],
            "subject": a["subject"],
            "same_reply": int((a["reply"], a["finish"]) == (b["reply"], b["finish"])),
            **{
                f"{tag}_{k}": r[k]
                for tag, r in (("first", a), ("repeat", b))
                for k in ("reused", "first_text_ms", "command_s", "exact")
            },
        }
