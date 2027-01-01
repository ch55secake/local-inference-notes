"""Reconstruct the midrange comparisons, including every recorded timing."""

import argparse
import csv
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from statistics import median

import alignment_stats
import arrange_stats
import begin_stats
import board
import boundary
import choice
import client_trials
import confirm
import copy_stats
import declaration_stats
import dialogue_trial
import edit_stats
import edits
import elapsed
import end_trial
import frame_stats
import function_check
import gpu_stats
import growing_stats
import history_stats
import index_stats
import input_stats
import mixed_stats
import name_stats
import offset_stats
import output_rows
import output_trial
import pair_stats
import paired
import patches
import paths
import preload_stats
import project_trial
import protect_stats
import recall
import root_stats
import root_trial
import rotation
import rows_stats
import shift_stats
import source_trials
import span_stats
import switch_trial
import target
import token_match
import turn_stats
import version_trial
import within_stats
import workload
from client_profiles import CLIENTS
from probe import messages, question, source, tests
from report import load as load_trace
from report import require, streaming

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SIZES = workload.SIZES
WRITING = tuple(task[0] for task in workload.WRITING)


def load(folder, stem):
    if stem == "fallback":
        return span_stats.load_fallback(folder)
    return load_trace(folder, stem)


def digest(text):
    return hashlib.sha256(
        json.dumps(messages(text), ensure_ascii=False).encode()
    ).hexdigest()


@lru_cache(maxsize=32)
def recover(trial, size, lines, first_hash):
    """Find the deterministic padding from the first request, without weights."""
    text, keys = source(f"R{trial}-{size}", lines)
    for n in range(60):
        padded = text + " ok" * n
        if digest(padded + question("willow")) == first_hash:
            return padded, keys
    raise ValueError(f"Cannot reconstruct {trial} at {size}")


def first(row):
    return row["visible_ms"] + row.get("hint_ms", 0)


def total(rows):
    return sum(row["e2e_ms"] + row.get("hint_ms", 0) for row in rows) / 1000


def mean_steps(rows):
    return sum(row["counts"]["accepted_tokens"] for row in rows) / sum(
        row["counts"]["drafts"] for row in rows
    )


def select(rows, *kinds):
    return [row for row in rows if row["kind"] in kinds]


def by_size(rows, size):
    return [r for r in rows if r["size"] == size]


def alone(rows, kind):
    (row,) = select(rows, kind)
    return row


def matched(before, after):
    for a, b in zip(before, after, strict=True):
        for field in (
            "case",
            "sha256",
            "input_tokens",
            "temperature",
            "seed",
            "limit",
            "expected",
            "drafts",
        ):
            require(a[field] == b[field], (a["case"], field))


def inputs(row, text, expected, limit, temp, seed):
    require(
        row["sha256"] == digest(text)
        and row["expected"] == expected
        and row["limit"] == limit
        and row["temperature"] == temp
        and row["seed"] == seed,
        row["case"],
    )


def validate(rows, stem, *, page=576):
    for r in rows:
        ct = r["counts"]
        require(
            ct["verified_tokens"] > 0
            and ct["accepted_tokens"] <= ct["verified_tokens"]
            and r["proc"]["swap_bytes"] == 0,
            r["case"],
        )
        if "tail_tokens" in r:
            require(r["tail_tokens"] > 0 and r["hint_ms"] > 0, r["case"])

    if stem in {"main", "confirm"}:
        trial = 4187 if stem == "main" else confirm.TRIAL
        sizes = SIZES if stem == "main" else confirm.SIZES
        require(len(rows) == len(sizes) * (10 if stem == "main" else 15), stem)
        for n in sizes:
            group = by_size(rows, n)
            initial = group[0]
            require(
                initial["input_tokens"] == n and initial["reused"] == 0, initial["case"]
            )
            base, keys = recover(trial, n, initial["lines"], initial["sha256"])
            if stem == "main":
                for r, task in zip(group, workload.plan(base, keys), strict=True):
                    kind, text, suffix, answer, limit, temp, seed = task
                    require(kind == r["kind"], r["case"])
                    inputs(r, text + suffix, answer, limit, temp, seed)
            else:
                tasks = confirm.cases(n, base, keys)
                for r, task in zip(group, tasks, strict=True):
                    key, suffix, seed, limit, temp, answer = task
                    require(key == r["kind"], r["case"])
                    inputs(r, base + suffix, answer, limit, temp, seed)
    elif stem == "source":
        require(len(rows) == 27, stem)
        sources = source_trials.collect()
        for size in SIZES:
            tasks = source_trials.cases(size, sources)
            for r, task in zip(by_size(rows, size), tasks, strict=True):
                key, phase, text, tail, answer, _ = task
                require((key, phase) == (r["kind"], r["phase"]), r["case"])
                inputs(r, text + tail, answer, 24, 0, 751)
    elif stem in ("projects", "unfinished", "interleaved"):
        design = list(
            project_trial.schedule(
                source_trials.collect(),
                project_trial.POLICIES[::-1]
                if stem == "projects"
                else project_trial.POLICIES,
            )
        )
        if stem == "unfinished":
            design = design[:7]
        elif stem == "interleaved":
            design = design[:26]
        for row, (meta, body, suffix, answer) in zip(rows, design, strict=True):
            require(all(row[k] == v for k, v in meta.items()), row["case"])
            require(
                row["drafts"] == 4 and (row["visit"] > 1 or row["reused"] == 0),
                row["case"],
            )
            inputs(row, body + suffix, answer, 24, 0, 751)
    elif stem == "partial1":
        shift_stats.validate(rows, 1, recover, inputs, completed=3)
    elif stem in ("aborted", "prelude"):
        shift_stats.validate(
            rows, 0, recover, inputs, completed=20 if stem == "aborted" else 6
        )
    elif stem in ("shift0", "shift1", "shift2"):
        shift_stats.validate(rows, int(stem[-1]), recover, inputs)
    elif stem in ("keep0", "keep1"):
        shift_stats.validate(
            rows, int(stem[-1]), recover, inputs, completed=18, during=True
        )
    elif stem in ("flagtest", "flagcheck"):
        tag = "settings" if stem == "flagtest" else "check"
        for row, spec in zip(rows, switch_trial.checks(tag), strict=True):
            require(all(row[k] == v for k, v in spec.items()), row["case"])
            require(
                row["reused"] == 0
                and row["input_tokens"] == 16384
                and row["drafts"] == 4,
                row["case"],
            )
            base, keys = recover(row["trial"], row["size"], row["lines"], row["sha256"])
            inputs(row, base + question("willow"), keys["willow"], 24, 0, 751)
    elif stem in ("switches", "flags", "paused"):
        documents = {}
        plan = list(switch_trial.schedule(rejected=stem == "flags"))
        if stem == "flags":
            plan = plan[:11]
        elif stem == "paused":
            plan = plan[:2]
        for row, target_row in zip(rows, plan, strict=True):
            require(all(row[k] == v for k, v in target_row.items()), row["case"])
            key = row["trial"]
            if row["visit"] == 1:
                require(
                    row["reused"] == 0 and row["input_tokens"] == row["size"],
                    row["case"],
                )
                doc = recover(key, row["size"], row["lines"], row["sha256"])
                require(key not in documents or documents[key] == doc, key)
                documents[key] = doc
            base, keys = documents[key]
            flag = row["kind"]
            require(row["drafts"] == 4, row["case"])
            inputs(row, base + question(flag), keys[flag], 24, 0, 751)
    elif stem == "firstreads":
        require(len(rows) == 2 and all(r["reused"] == 0 for r in rows), stem)
        matched(load(DATA / "edge", "rotation")[:2], rows)
        root = DATA / "history-opening"
        require(
            (root / "firstreads.txt").read_text().strip()
            == "A-amber hold 2026-12-31T07:01:59",
            stem,
        )
        list(paths.parse(root / "firstreads.check", iter(rows), "history", require))
    elif stem in ("truncated", "retry"):
        require(len(rows) == 6, stem)
        matched(load(DATA / "edge", "rotation")[:6], rows)
    elif stem == "held":
        require(len(rows) == 9, stem)
        matched(load(DATA / "edge", "edits")[:9], rows)
    elif stem in ("rotation", "opening"):
        docs = {}
        for r, (doc, tag) in zip(rows, rotation.ORDER, strict=True):
            size, trial = rotation.FILES[doc]
            if tag == "willow":
                docs[doc] = recover(trial, size, r["lines"], r["sha256"])
                require(r["reused"] == 0, r["case"])
            base, keys = docs[doc]
            inputs(r, base + question(tag), keys[tag], 24, 0, 751)
    elif stem == "cold":
        require(len(rows) == 1 and rows[0]["reused"] == 0, stem)
        require(rows[0]["salt"] == "independent-terminal-revision", stem)
        main = load(DATA / "full", "edits")
        matched(main[-1:], rows)
    elif stem == "edits":
        base, keys = recover(
            edits.TRIAL, edits.SIZE, rows[0]["lines"], rows[0]["sha256"]
        )
        for r, task in zip(rows, edits.revisions(base), strict=True):
            pos, text, tail, answer, _ = task
            require(r["permille"] == pos, r["case"])
            inputs(r, text + tail, answer or keys["willow"], 24, 0, 751)
    elif stem == "partial":
        # The original runner aborted on request 13 before writing its JSON.
        # Keep the twelve completed rows and its final unrounded cache count.
        log = (DATA / "retained/partial.txt").read_text().splitlines()
        require(len(rows) == 12 and len(log) == 13, stem)
        require(log[-1].startswith("65536-message-4 65557 reuse 64512 "), stem)
        matched(load(DATA / "seven", "widths")[:12], rows)
    elif stem == "widths":
        widths = [2, 3, 4, 6, 8]
        if len(rows) == 24:
            widths.append(7)
        require(len(rows) == 4 * len(widths), stem)
        for k in widths:
            group = [r for r in rows if r["drafts"] == k]
            require([r["kind"] for r in group] == [*WRITING, "copy"], stem)

    elif stem in {"patches", "extra"}:
        text = source_trials.archive(65536, source_trials.collect()) + "\n\n"
        widths = sorted({r["drafts"] for r in rows})
        tasks = list(patches.tasks())
        require(widths in ([4, 6, 8], [4, 6, 7, 8], [7]), stem)
        require(len(rows) == len(tasks) * len(widths), stem)
        for i, (key, tail, answer, seed) in enumerate(tasks):
            subset = [r for r in rows if r["index"] == i]
            offset = i % len(widths)
            for j, (r, k) in enumerate(
                zip(subset, widths[offset:] + widths[:offset], strict=True)
            ):
                require(
                    (r["kind"], r["drafts"], r["ordinal"]) == (key, k, j), r["case"]
                )
                inputs(r, text + tail, answer, 768, 0, seed)
    elif stem == "inputs":
        input_stats.check(rows)
    elif stem in root_stats.FILES:
        root_trial.validate(rows, require)
    elif stem == "dialogue":
        dialogue_trial.validate(rows, require)
    elif stem == "turns":
        turn_stats.validate(rows)
    elif stem == "rows":
        rows_stats.validate(rows, inputs, recover)
    elif stem == "offsets":
        offset_stats.validate(rows, inputs, require)
    elif stem == "endings":
        check_endings(rows)
    elif stem == "recopy":
        within_stats.check_transcription(rows, recover, require, inputs)
    elif stem == "within":
        within_stats.validate(rows, recover, require, inputs)
    elif stem == "versions":
        check_versions(rows, page)
    elif stem in ("proposals", "fallback"):
        span_stats.validate(rows, backoff=stem == "fallback")
    elif stem in ("practice", "interrupted"):
        validate_choice(rows, stem)
    elif stem == "recall":
        for row, (trial, size, idx, label, layout, turns, _, answer) in zip(
            rows, recall.cases(), strict=True
        ):
            payload = json.dumps(turns, ensure_ascii=False).encode()
            require(
                (row["trial"], row["size"], row["index"], row["kind"], row["layout"])
                == (trial, size, idx, label, layout)
                and row["case"] == f"{trial}-{size}-{label}-{layout}"
                and row["sha256"] == hashlib.sha256(payload).hexdigest()
                and row["expected"] == answer
                and row["seed"] == 751
                and row["temperature"] == 0
                and row["drafts"] == 4
                and row["limit"] == 24
                and abs(row["input_tokens"] - size) < 1024,
                row["case"],
            )
    elif stem in {"examples", "transfer"}:
        validate_output(rows, stem)
    elif stem in {"writing", "functions", "reverse"}:
        validate_choice(rows, stem)
    elif stem in {"pilot", "follow", "second"}:
        plans = boundary.cases(stem, source_trials.collect())
        for row, (n, i, k, mode, turns, _, answer, seed) in zip(
            rows, plans, strict=True
        ):
            payload = json.dumps(turns, ensure_ascii=False).encode()
            require(
                (n, i, k, mode)
                == (row["size"], row["index"], row["kind"], row["layout"])
                and row["case"] == f"{n}-{k}-{mode}"
                and row["sha256"] == hashlib.sha256(payload).hexdigest()
                and row["expected"] == answer
                and row["limit"] == 768
                and row["temperature"] == 0
                and row["drafts"] == 6
                and row["seed"] == seed,
                row["case"],
            )
    elif stem in {"audit0", "audit479"}:
        original = load("aligned", stem)
        matched(original, rows)
        for i, (row, (label, prompt, answer)) in enumerate(
            zip(rows, tests(), strict=True)
        ):
            require(row["case"] == f"{label}-{i}", stem)
            inputs(row, prompt, answer, 96, 0.7, 44201 + i + int(stem[5:]))
    else:
        raise ValueError(stem)
    return rows


def check_versions(rows, page):
    require(len(rows) == len(version_trial.ORDER) * 3, "version trace")
    for n in SIZES:
        group = by_size(rows, n)
        m = group[0]
        length = version_trial.length(n)
        require(
            m["input_tokens"] == length
            and not m["reused"]
            and length - 500 < m["position"] < length - 128,
            m["case"],
        )
        plan = version_trial.tasks(n, m["lines"], m["padding"])
        for row, (step, version, text, suffix, answer) in zip(group, plan, strict=True):
            require(
                row["case"] == f"{n}-{step}-{version}"
                and row["salt"] == f"file-fork-{n}"
                and row["version"] == version
                and row["step"] == step
                and row["drafts"] == 4
                and row["position"] == m["position"]
                and row["padding"] == m["padding"]
                and row["lines"] == m["lines"],
                row["case"],
            )
            inputs(row, text + suffix, answer, 24, 0, 751)
            if step in (2, 4):
                require(row["reused"] <= (length - 1) // page * page, row["case"])


def check_endings(rows):
    require(len(rows) == 12 * 3 * 3, "file endings")
    stream = iter(rows)
    for num, size, active, offset, n, arms in end_trial.design():
        for arm in arms:
            for label in end_trial.LABELS:
                r = next(stream)
                if label == "willow":
                    require(r["input_tokens"] == n and not r["reused"], r["case"])
                    doc, keys = recover(
                        end_trial.TRIAL + num, n, r["lines"], r["sha256"]
                    )
                    require((n % 64 < r["tail_tokens"]) == active, r["case"])
                    require(
                        ((n - r["tail_tokens"]) // 64) % 9 == offset + (not active),
                        r["case"],
                    )
                require(
                    (
                        r["file"],
                        r["kind"],
                        r["size"],
                        r["eligible"],
                        r["offset"],
                        r["mode"],
                    )
                    == (num, label, size, active, offset, arm)
                    and r["case"] == f"{num}-{arm}-{label}"
                    and r["salt"] == f"file-end-{num}-{arm}"
                    and r["drafts"] == 4,
                    r["case"],
                )
                inputs(r, doc + question(label), keys[label], 24, 0, 751)


def endings(rows, page=576):
    for num, size, active, offset, n, arms in end_trial.design():
        bundle = [x for x in rows if x["file"] == num]
        base = [x for x in bundle if x["mode"] == "page"]
        for order, arm in enumerate(arms, 1):
            items = [x for x in bundle if x["mode"] == arm]
            for x, y in zip(items, base, strict=True):
                for key in ("sha256", "tail_tokens", "input_tokens"):
                    require(x[key] == y[key], x["case"])
            first_read, one, two = items
            yield {
                "file": num,
                "band": size,
                "input": n,
                "eligible": int(active),
                "offset": (n - first_read["tail_tokens"]) // 64 * 64 % page
                if active
                else "",
                "mode": arm,
                "order": order,
                "read_ms": round(first(first_read), 3),
                "first_input": one["input_tokens"],
                "first_reused": one["reused"],
                "second_reused": two["reused"],
                "first_ms": round(first(one), 3),
                "second_ms": round(first(two), 3),
                "next_s": round(total(items[1:]), 4),
                "all_s": round(total(items), 4),
                "correct": sum(r["correct"] for r in items),
                "same_text": sum(
                    x["reply"] == y["reply"] for x, y in zip(items, base, strict=True)
                ),
            }


def ending_groups(table):
    for group, active in [("targeted", 1), ("control", 0), ("all", None)]:
        for mode in end_trial.ARMS:
            parts = [
                r
                for r in table
                if r["mode"] == mode and (active is None or r["eligible"] == active)
            ]
            baseline = {r["file"]: r for r in table if r["mode"] == "page"}
            yield {
                "set": group,
                "mode": mode,
                "files": len(parts),
                "median_read_ms": round(median(x["read_ms"] for x in parts), 2),
                "median_first_ms": round(median(x["first_ms"] for x in parts), 2),
                "median_second_ms": round(median(x["second_ms"] for x in parts), 2),
                "more_reuse": sum(
                    x["first_reused"] > baseline[x["file"]]["first_reused"]
                    for x in parts
                ),
                "less_reuse": sum(
                    x["first_reused"] < baseline[x["file"]]["first_reused"]
                    for x in parts
                ),
                "faster": sum(
                    x["first_ms"] < baseline[x["file"]]["first_ms"] for x in parts
                ),
                **{
                    k: round(sum(x[k] for x in parts), 4)
                    for k in ("next_s", "all_s", "correct", "same_text")
                },
            }


def csv_file(dest, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No records for {dest.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_main(arm, rows):
    for size in SIZES:
        group = by_size(rows, size)
        fresh, change, restored = (
            alone(group, kind) for kind in ("willow", "edit", "restore")
        )
        follow = select(group, "amber", "harbour")
        writing = select(group, *WRITING)
        copies = select(group, "copy0", "copy1")
        yield {
            "profile": arm,
            "tokens": size,
            "fresh_ms": round(first(fresh), 2),
            "prefill_ms": round(fresh["prefill_ms"], 2),
            "follow_ms": round(median(map(first, follow)), 2),
            "edit_ms": round(first(change), 2),
            "edit_reused": change["reused"],
            "restore_ms": round(first(restored), 2),
            "writing_tps": round(streaming(writing), 2),
            "accepted_per_step": round(mean_steps(writing), 4),
            "copy_tps": round(streaming(copies), 2),
            "seconds": round(total(group), 3),
            "checked": sum(r["correct"] is not None for r in group),
            "passed": sum(r["correct"] is True for r in group),
        }


def summarize_widths(arm, rows):
    for k in sorted({r["drafts"] for r in rows}):
        group = [r for r in rows if r["drafts"] == k]
        writing = select(group, *WRITING)
        copy = alone(group, "copy")
        yield {
            "profile": arm,
            "drafts": k,
            "writing_tps": round(streaming(writing), 2),
            "writing_tokens": sum(r["generated"] for r in writing),
            "minimum_reused": min(r["reused"] for r in group),
            "below_65280": sum(r["reused"] < 65536 - 256 for r in group),
            "accepted_per_step": round(mean_steps(writing), 4),
            "copy_tps": round(streaming(select(group, "copy")), 2),
            "copy_exact": int(copy["reply"] == workload.REFERENCE),
            "copy_tokens": copy["generated"],
            "copy_input": copy["input_tokens"],
            "copy_reuse": copy["reused"],
            "copy_first_ms": round(first(copy), 2),
            "copy_total_ms": round(1000 * total([copy]), 2),
            "copy_overall_tps": round(copy["generated"] / total([copy]), 2),
        }


def summarize_requests(arm, suite, rows):
    for r in rows:
        yield {
            "profile": arm,
            "case": r["case"],
            "suite": suite,
            "tokens": r["input_tokens"],
            "reused": r["reused"],
            "before_change": r.get("prefix", ""),
            "drafts": r["drafts"],
            "temperature": r["temperature"],
            "output": r["generated"],
            "hint_ms": round(r.get("hint_ms", 0), 3),
            "first_ms": round(first(r), 3),
            "prefill_ms": round(r["prefill_ms"], 3),
            "total_ms": round(total([r]) * 1000, 3),
            "stream_tps": round(r["decode_tps"], 3) if r["decode_tps"] else "",
            "max_gap_ms": r["max_gap_ms"],
            "finish": r["finish"],
            "passed": int(r["correct"]) if r["correct"] is not None else "",
            "reconstructed_exact": int(r["exact"]) if "exact" in r else "",
            "post_ms": r.get("post_ms", ""),
            "rejection": r.get("rejection", ""),
            "proposals": int(r["counts"]["draft_tokens"]),
            "verified": int(r["counts"]["verified_tokens"]),
            "accepted": int(r["counts"]["accepted_tokens"]),
        }


def file_summary(groups):
    for (profile, suite), rows in sorted(groups.items()):
        if suite != "source":
            continue
        matched(groups["reference", "source"], rows)
        for n in SIZES:
            group = by_size(rows, n)
            first_input = group[0]
            changes = [row for row in group if row["phase"] == "edit"]
            restores = [row for row in group if row["phase"] == "restore"]
            yield {
                "profile": profile,
                "size": n,
                "files": len(source_trials.FILES[str(n)]),
                "tokens": first_input["input_tokens"],
                "first_s": round(first(first_input) / 1000, 3),
                "late_s": round(first(alone(changes, "late")) / 1000, 3),
                "middle_s": round(first(alone(changes, "middle")) / 1000, 3),
                "early_s": round(first(alone(changes, "early")) / 1000, 3),
                "edits_s": round(total(changes), 3),
                "restores_s": round(total(restores), 3),
                "all_s": round(total(group), 3),
                "passed": sum(r["correct"] is True for r in group),
                "proposals": int(sum(r["counts"]["draft_tokens"] for r in group)),
            }


def client_calls(path, profile, originals, *, incomplete=False):
    """Validate terminal output separately from the instrumented HTTP trials."""
    rows = path.read_text().splitlines()
    sizes = SIZES
    if incomplete:
        require(rows[-2:] == rows[:2], path)
        rows = rows[:-2]
        sizes = SIZES[:2]
    require(len(rows) == 8 * len(sizes), path)
    for i, size in enumerate(sizes):
        sample = rows[8 * i : 8 * (i + 1)]
        require(sample[0].startswith("Temporary log on the running server."), size)
        require(sample[1].split()[-4:] == ["Token", "ms", "Text", "ms"], size)
        require(sample[-1].startswith("All five tickets matched."), size)
        initial = alone(by_size(originals, size), "willow")
        base, keys = recover(4187, size, initial["lines"], initial["sha256"])
        before = keys["harbour"]
        _, updated = workload.changed(base, keys, "harbour")
        queries = [
            ("First question", before),
            ("Follow-up", keys["amber"]),
            ("Reset", before),
            ("Late edit", updated),
            ("Undo", before),
        ]
        for line, (stage, expected) in zip(sample[2:-1], queries, strict=True):
            name, ticket, n, reused, token, visible = line.rsplit(None, 5)
            n, reused, token, visible = [
                int(x.replace(",", "")) for x in (n, reused, token, visible)
            ]
            require(
                name == stage
                and ticket == expected
                and abs(n - size) < 512
                and 0 <= reused < n
                and min(token, visible) > 0,
                (profile, size, stage),
            )
            yield {
                "client": profile,
                "band": size,
                "step": stage,
                "answer": ticket,
                "input": n,
                "reused": reused,
                "token_ms": token,
                "visible_ms": visible,
            }


def switch_summary(switches):
    for name in dict.fromkeys(row["scenario"] for row in switches):
        group = [r for r in switches if r["scenario"] == name]
        policies = ("one", "two", "anchors") if name == "project" else ("one", "two")
        samples = [[r for r in group if r["policy"] == key] for key in policies]
        for visit in zip(*samples, strict=True):
            left = visit[0]
            require(
                len({r["case"] for r in visit})
                == len({r["salt"] for r in visit})
                == len(visit),
                name,
            )
            for right in visit[1:]:
                matched([left], [{**right, "case": left["case"]}])
            out = {
                "scenario": name,
                "step": left["step"],
                "document": left["document"],
                "visit": left["visit"],
                "input": left["input_tokens"],
                "same_text": int(len({r["reply"] for r in visit}) == 1),
            }
            if name == "project":
                out.update(phase=left["phase"], expected=left["expected"])
            for r in visit:
                fields = {
                    "reused": r["reused"],
                    "first_ms": round(first(r), 3),
                    "total_ms": round(total([r]) * 1000, 3),
                    "correct": int(r["correct"]),
                }
                out.update({r["policy"] + "_" + k: v for k, v in fields.items()})
            yield out


def switches_by_policy(rows, policies=None):
    """Summarize independent first reads and subsequent visits separately."""
    labels = list(dict.fromkeys(row["scenario"] for row in rows))
    for case in labels + (["pooled"] if len(labels) > 1 else []):
        subset = [row for row in rows if case in (row["scenario"], "pooled")]
        for policy in policies or (
            ("one", "two", "anchors") if case == "project" else ("one", "two")
        ):
            group = [row for row in subset if row["policy"] == policy]
            loads = [row for row in group if row["visit"] == 1]
            returns = [row for row in group if row["visit"] > 1]
            require(
                len(loads) == (6 if case == "pooled" else 3)
                and len(returns) == 2 * len(loads)
                and not any(row["reused"] for row in loads),
                (case, policy),
            )
            yield {
                "scenario": case,
                "policy": policy,
                "opens": len(loads),
                "returns": len(returns),
                "hits": sum(row["reused"] > 0 for row in returns),
                "tokens_reused": sum(row["reused"] for row in returns),
                "correct": sum(row["correct"] for row in group),
                "open_s": round(total(loads), 6),
                "return_s": round(total(returns), 6),
                "total_s": round(total(group), 6),
            }


def rotation_summary(groups):
    old = groups["reference", "rotation"]
    for (name, suite), rows in sorted(groups.items()):
        if suite != "rotation":
            continue
        matched(old, rows)
        for i, row in enumerate(rows, 1):
            yield {
                "profile": name,
                "step": i,
                "document": row["document"],
                "key": row["kind"],
                "input": row["input_tokens"],
                "reused": row["reused"],
                "visible_ms": round(first(row), 2),
                "total_ms": round(total([row]) * 1000, 2),
                "passed": int(row["correct"]),
            }


def read_all():
    groups = {}
    for path in sorted(DATA.glob("*/*.trace")):
        if path.stem in {"micro", "components"}:
            continue
        groups[path.parent.name, path.stem] = validate(
            load(path.parent, path.stem),
            path.stem,
            page=1152 if path.parent.name == "edge8" else 576,
        )
    if ("edge8", "interrupted") in groups:
        incomplete = groups["edge8", "interrupted"]
        matched(groups["copies8", "practice"][: len(incomplete)], incomplete)
        completed = [r for r in incomplete if r["kind"] != "load"]
        require(
            len(completed) == 60 and sum(map(unfenced, completed)) == 38,
            "partial edits",
        )
        gpu_stats.check_stop(DATA / "edge8/sensors.csv", 80, 93.25, 76.06, 50.85)
    if ("trio", "flags") in groups:
        paths.check_controls(groups, DATA / "trio", require)
    if ("trio", "unfinished") in groups:
        gpu_stats.check_stop(DATA / "trio-verify/ended.csv", 564, 90.5, 47.34, 45.85)
        incomplete = groups["trio", "unfinished"]
        list(
            paths.parse(
                DATA / "trio/unfinished.check", iter(incomplete), "trio", require
            )
        )
        require(
            (DATA / "trio/unfinished.txt").read_text().split()
            == ["project-two-8", "hold", "2026-12-31T04:53:26"],
            "last unfinished request",
        )
        if ("anchors", "interleaved") in groups:
            matched(incomplete, groups["anchors", "interleaved"][: len(incomplete)])
    if ("anchors", "interleaved") in groups:
        gpu_stats.check_voluntary_stop(DATA / "anchors")
        held = groups["anchors", "interleaved"]
        require(
            (DATA / "anchors/interleaved.txt").read_text().split()
            == ["project-one-9", "hold", "2026-12-31T05:11:39"],
            "held ninth control",
        )
        list(
            paths.parse(
                DATA / "anchors/interleaved.check", iter(held), "anchors", require
            )
        )
        if ("anchors", "projects") in groups:
            repeated = {x["case"]: x for x in groups["anchors", "projects"]}
            matched(held, [repeated[r["case"]] for r in held])
    for stem in ("interleaved", "projects"):
        if ("anchors", stem) not in groups:
            continue
        source = {
            (r["size"], r["phase"]): r
            for r in groups["edge", "source"]
            if r["kind"] == "late"
        }
        for row in groups["anchors", stem]:
            prior = source[row["size"], row["phase"]]
            matched([prior], [{**row, "case": prior["case"]}])
            # A first edit cannot reuse a checkpoint containing the old number.
            # Use the reported source-only length as a conservative bound here.
            if row["phase"] == "edit":
                require(row["reused"] <= prior["prefix"], ("past edit", row["case"]))
    if ("spread1-build", "partial1") in groups:
        held = groups["spread1-build", "partial1"]
        root = DATA / "spread1-build"
        list(paths.parse(root / "partial1.check", iter(held), "spread1", require))
        require(
            (root / "partial1.txt").read_text().strip()
            == "shift-1-anchors-4 hold 2026-12-31T10:14:53"
            and (root / "pending.txt").read_text().split()[0] == "shift-1-anchors-4",
            root,
        )
        if ("spread1", "shift1") in groups:
            matched(held, groups["spread1", "shift1"][: len(held)])
    if ("spread-cut", "prelude") in groups:
        held = groups["spread-cut", "prelude"]
        root = DATA / "spread-cut"
        list(paths.parse(root / "prelude.check", iter(held), "spread0", require))
        require(
            (root / "prelude.txt").read_text().strip()
            == "shift-0-two-7 hold 2026-12-31T09:06:50",
            root,
        )
        require((root / "pending.txt").read_text().split()[0] == "shift-0-two-7", root)
        gpu_stats.check_stop(root / "session.csv", 163, 84.5, 52.09, 43.85, limit=84)
        if ("spread0", "shift0") in groups:
            matched(held, groups["spread0", "shift0"][: len(held)])
    if ("spread-old", "aborted") in groups:
        rows = groups["spread-old", "aborted"]
        root = DATA / "spread-old"
        file = root / "aborted.check"
        trace = list(paths.parse(file, iter(rows), "spread-old", require))
        require(
            len(trace) == 20
            and trace[18]["extra_attempts"] > 0
            and trace[19]["extra_attempts"] > 0,
            "carryover in early trial",
        )
        require(len(list(shift_stats.audit(file, rows))) == 40, "prior namespace")
        note = (root / "aborted.txt").read_text().splitlines()
        require(
            note
            == [
                "shift-0-spread-3 hold 2026-12-31T05:59:20",
                "2026-12-31T05:59:43 CPU at 84.5°C reached the 84°C test cutoff",
            ],
            "halted worker",
        )
    if ("trio", "paused") in groups:
        gpu_stats.check_pause(DATA / "trio")
        partial = groups["trio", "paused"]
        list(paths.parse(DATA / "trio/paused.check", iter(partial), "trio", require))
        if ("trio", "switches") in groups:
            matched(partial, groups["trio", "switches"][: len(partial)])
    if ("trio-held", "opening") in groups:
        gpu_stats.check_stop(DATA / "trio-held/halted.csv", 191, 91.75, 43.12, 41.85)
        opening = groups["trio-held", "opening"]
        held = groups["trio-held", "held"]
        matched(groups["edge", "rotation"], opening)
        list(
            paths.parse(
                DATA / "trio-held/archived.check", iter(opening + held), "trio", require
            )
        )
        for stem, part in (("rotation", opening), ("edits", held)):
            if ("trio", stem) in groups:
                repeated = groups["trio", stem][: len(part)]
                matched(part, repeated)
                for a, b in zip(part, repeated, strict=True):
                    require(
                        (a["reply"], a["reused"]) == (b["reply"], b["reused"]),
                        ("four-slot repeat", a["case"]),
                    )
    if ("history", "truncated") in groups:
        gpu_stats.check_stop(DATA / "history/truncated.csv", 108, 90.5, 72.66, 45.85)
    if ("history", "retry") in groups:
        gpu_stats.check_stop(DATA / "history/retry.csv", 124, 90.5, 71.47, 44.85)
        for a, b in zip(
            groups["history", "truncated"], groups["history", "retry"], strict=True
        ):
            require(
                (a["reply"], a["reused"]) == (b["reply"], b["reused"]),
                "repeat of partial rotation",
            )
    for stem in ("versions", "endings"):
        if ("edge8", stem) in groups:
            matched(groups["edge", stem], groups["edge8", stem])
    pages = list(map(json.loads, (DATA / "wide/pages.check").read_text().splitlines()))
    require([r["query"] for r in pages] == [1, 3, 4, 5, 7, 8, 9], "page checks")
    require(
        all(r["recent"] == 7 and r["checked"] == 131073 - r["query"] for r in pages),
        "page coverage",
    )
    gpu_stats.staging_checks(DATA / "packed/pack.check")
    return groups


def compare_runs(groups):
    """Track changes to timing and answers independently, including misses."""
    audits = ("audit0", "audit479")
    for suite, base in [
        ("main", "reference"),
        ("edits", "seven"),
        ("source", "reference"),
        ("rotation", "reference"),
        ("confirm", "reference"),
        ("audit", "reference"),
    ]:
        if suite == "audit":
            # The aligned directory in Note 5 is the unmodified BF16 service.
            controls = [r for stem in audits for r in load("aligned", stem)]
            runs = {base: controls}
            for arm, stem in sorted(groups):
                if stem == "audit0" and (arm, "audit479") in groups:
                    runs[arm] = [r for key in audits for r in groups[arm, key]]
        else:
            runs = {arm: g for (arm, key), g in groups.items() if key == suite}
        original = runs[base]
        for arm, tested in sorted(runs.items()):
            matched(original, tested)
            # Count the twelve successive revisions after the initial read.
            a, b = (
                (original[1:], tested[1:]) if suite == "edits" else (original, tested)
            )
            graded = [
                (x, y) for x, y in zip(a, b, strict=True) if x["correct"] is not None
            ]
            require(all(y["correct"] is not None for _, y in graded), (suite, arm))
            yield {
                "suite": suite,
                "versus": base,
                "profile": arm,
                "requests": len(b),
                "graded": len(graded),
                "passed": sum(y["correct"] for _, y in graded),
                "gained": sum(y["correct"] and not x["correct"] for x, y in graded),
                "lost": sum(x["correct"] and not y["correct"] for x, y in graded),
                "identical": sum(
                    x["reply"] == y["reply"] for x, y in zip(a, b, strict=True)
                ),
                "zero_reuse": sum(row["reused"] == 0 for row in b),
                "prefill_s": round(sum(row["prefill_ms"] for row in b) / 1000, 3),
                "seconds": round(total(b), 3),
            }


def confirm_summary(rows, candidate):
    matched(rows, candidate)
    for n in (*confirm.SIZES, 0):
        for temp in (0, 0.7):
            a, b = (
                [
                    r
                    for r in series
                    if r["expected"] is None
                    and r["temperature"] == temp
                    and (not n or r["size"] == n)
                ]
                for series in (rows, candidate)
            )
            same = [
                (x, y) for x, y in zip(a, b, strict=True) if x["reply"] == y["reply"]
            ]
            yield {
                "tokens": n or "all",
                "temperature": temp,
                "pairs": len(a),
                "original_tps": round(streaming(a), 3),
                "focus_tps": round(streaming(b), 3),
                "gain_pct": round(100 * (streaming(b) / streaming(a) - 1), 2),
                "faster_streams": sum(
                    y["decode_tps"] > x["decode_tps"] for x, y in zip(a, b, strict=True)
                ),
                "same_text": len(same),
                "matched_original_tps": round(streaming([x for x, _ in same]), 3)
                if same
                else "",
                "matched_focus_tps": round(streaming([y for _, y in same]), 3)
                if same
                else "",
                "original_tokens": sum(r["generated"] for r in a),
                "focus_tokens": sum(r["generated"] for r in b),
                "original_s": round(total(a), 3),
                "focus_s": round(total(b), 3),
                "original_stop": sum(r["finish"] == "stop" for r in a),
                "focus_stop": sum(r["finish"] == "stop" for r in b),
            }


def definition(text):
    match = re.search(r"(?m)^(?:async\s+)?def\s+([^\W\d]\w*)\s*\(", text)
    return match[1] if match else None


def same_name(row):
    expected = definition(row["expected"])
    require(bool(expected), row["case"])
    return expected == definition(row["reply"])


def unfenced(row):
    return row["finish"] == "stop" and target.unfence(row["reply"]) == row["expected"]


@lru_cache(maxsize=1)
def original_functions():
    files = HERE.parent
    entries = json.loads((files / "rtx3060/qwen35/stride/placement.json").read_text())
    code = {k: src for k, _, src, _ in entries}
    items = json.loads((files / "lookup/tasks.json").read_text())
    code.update({f"{i:02d}-{t['name']}": t["source"] for i, t in enumerate(items, 1)})
    require(len(code) == 48, "edit fixtures")
    return code


def emitted(row):
    source = original_functions()[row["kind"]]
    require(definition(source) == definition(row["expected"]), row["case"])
    try:
        output = target.function_only(source, row["reply"], row["finish"])
    except ValueError:
        return False
    r = output == row["expected"]
    require(r == unfenced(row), row["case"])
    return True


def boundary_summary(groups):
    for (arm, suite), rows in sorted(groups.items()):
        if suite not in ("pilot", "follow", "second"):
            continue
        for n, mode in sorted({(row["size"], row["layout"]) for row in rows}):
            part = [r for r in rows if r["size"] == n and r["layout"] == mode]
            yield {
                "profile": arm,
                "suite": suite,
                "size": n,
                "layout": mode,
                "cases": len(part),
                "min_input": min(r["input_tokens"] for r in part),
                "max_input": max(r["input_tokens"] for r in part),
                "name": sum(map(same_name, part)),
                "exact": sum(r["correct"] for r in part),
                "without_fence": sum(map(unfenced, part)),
                "emitted": sum(map(emitted, part)),
                "capped": sum(r["finish"] == "length" for r in part),
                "seconds": round(total(part), 3),
                "generation_s": round(
                    sum((r["e2e_ms"] - r["visible_ms"]) for r in part) / 1000, 3
                ),
                "first_ms": round(median(map(first, part)), 2),
                "stream_tps": round(streaming(part), 3),
            }


def recall_summary(groups):
    for (profile, suite), rows in groups.items():
        if suite != "recall":
            continue
        for trial in recall.TRIALS:
            for size in recall.SIZES:
                selected = [r for r in by_size(rows, size) if r["trial"] == trial]
                first_read = selected[0]
                arms = [
                    [r for r in selected[1:] if r["layout"] == l]
                    for l in ("plain", "separate")
                ]
                a, b = arms
                require(
                    len(a) == len(b) == 16
                    and sum(r["layout"] == "plain" for r in selected[1::2]) == 8,
                    trial,
                )
                for p, q in zip(a, b, strict=True):
                    require(
                        p["kind"] == q["kind"] and p["expected"] == q["expected"],
                        p["case"],
                    )
                yield {
                    "profile": profile,
                    "file": trial,
                    "size": size,
                    "input": first_read["input_tokens"],
                    "load_pass": int(first_read["correct"]),
                    "read_ms": round(first(first_read), 2),
                    "pairs": len(a),
                    "plain_correct": sum(x["correct"] for x in a),
                    "separate_correct": sum(x["correct"] for x in b),
                    "gained": sum(
                        y["correct"] and not x["correct"]
                        for x, y in zip(a, b, strict=True)
                    ),
                    "lost": sum(
                        x["correct"] and not y["correct"]
                        for x, y in zip(a, b, strict=True)
                    ),
                    "plain_ms": round(median(map(first, a)), 2),
                    "separate_ms": round(median(map(first, b)), 2),
                    "plain_s": round(total(a), 3),
                    "separate_s": round(total(b), 3),
                }


def validate_output(rows, stem):
    plans = output_trial.plan(stem, source_trials.collect())
    for row, (n, idx, label, mode, turns, _, function, answer, seed) in zip(
        rows, plans, strict=True
    ):
        payload = json.dumps(turns, ensure_ascii=False).encode()
        reading = mode == "load"
        require(
            (row["size"], row["index"], row["kind"], row["mode"])
            == (n, idx, label, mode)
            and row["case"] == f"{n}-{idx}-{label}-{mode}"
            and row["sha256"] == hashlib.sha256(payload).hexdigest()
            and row["expected"] == (answer if reading else None)
            and row["seed"] == seed
            and row["temperature"] == 0
            and row["drafts"] == (4 if reading else 6)
            and row["limit"] == (24 if reading else 768),
            row["case"],
        )
        if not reading:
            result = output_trial.grade(
                function, mode, answer, row["reply"], row["finish"]
            )
            require(
                result == (row["exact"], row["rejection"])
                and 0 <= row["post_ms"] < 1000,
                row["case"],
            )


def output_pairs(groups):
    files = source_trials.collect()
    for (arm, suite), rows in sorted(groups.items()):
        if suite not in {"examples", "transfer"}:
            continue
        functions = list(output_trial.tasks(suite))
        for n in output_trial.SIZES:
            archive = source_trials.archive(n, files)
            group = by_size(rows, n)
            require(group[0]["mode"] == "load" and len(group) == 49, suite)
            for i in range(1, 49, 2):
                pair = group[i : i + 2]
                a, b = [
                    next(row for row in pair if row["mode"] == k)
                    for k in output_trial.MODES
                ]
                require(a["index"] == b["index"] and a["kind"] == b["kind"], suite)
                _, code, request, want, _ = functions[a["index"] - 1]
                require(
                    want.strip() not in archive and request.strip() not in archive,
                    a["case"],
                )
                entry = {
                    "profile": arm,
                    "pack": suite,
                    "size": n,
                    "example": a["index"],
                    "case": a["kind"],
                    "first": pair[0]["mode"],
                    "original_in_archive": int(code.strip() in archive),
                }
                for prefix, item in [("whole", a), ("fragments", b)]:
                    entry.update(
                        {
                            prefix + "_input": item["input_tokens"],
                            prefix + "_reused": item["reused"],
                            prefix + "_output": item["generated"],
                            prefix + "_code": int(item["exact"]),
                            prefix + "_rejected": item["rejection"],
                            prefix + "_ms": round(
                                total([item]) * 1000 + item["post_ms"], 4
                            ),
                        }
                    )
                yield entry


def output_summary(pairs):
    for profile, suite in sorted({(r["profile"], r["pack"]) for r in pairs}):
        for n in (*output_trial.SIZES, 0):
            items = [
                r
                for r in pairs
                if r["profile"] == profile
                and r["pack"] == suite
                and (not n or n == r["size"])
            ]
            require(len(items) == (24 if n else 48), suite)
            for mode, prefix in [
                ("whole", "whole"),
                ("fragments", "fragments"),
                ("estimated_retry", "fragments"),
            ]:
                retry = mode == "estimated_retry"

                def used(item, retry=retry, prefix=prefix):
                    return "whole" if retry and item["fragments_rejected"] else prefix

                def cost(item, key, retry=retry, prefix=prefix):
                    return item[prefix + key] + (
                        item["whole" + key]
                        if retry and item["fragments_rejected"]
                        else 0
                    )

                successes = sum(r[used(r) + "_code"] for r in items)
                rejected = sum(bool(r[used(r) + "_rejected"]) for r in items)
                seconds = sum(cost(r, "_ms") for r in items) / 1000
                common = [r for r in items if r["whole_code"] and r["fragments_code"]]
                yield {
                    "profile": profile,
                    "suite": suite,
                    "size": n or "pooled",
                    "mode": mode,
                    "cases": len(items),
                    "correct": successes,
                    "rejected": rejected,
                    "wrong_emitted": len(items) - successes - rejected,
                    "output_tokens": sum(cost(r, "_output") for r in items),
                    "all_s": round(seconds, 3),
                    "seconds_per_match": round(seconds / successes, 3)
                    if successes
                    else "",
                    "both_correct": len(common),
                    "both_s": round(sum(cost(r, "_ms") for r in common) / 1000, 3),
                }


def output_intervals(pairs):
    """Keep both sizes of each function together, including rejected attempts."""
    for profile, suite in sorted({(r["profile"], r["pack"]) for r in pairs}):
        items = [r for r in pairs if r["profile"] == profile and r["pack"] == suite]
        for metric in ("code", "ms"):
            values = []
            for key in ("whole", "fragments"):
                values.append(
                    [
                        sum(r[key + "_" + metric] for r in items if r["example"] == idx)
                        for idx in range(1, 25)
                    ]
                )
            times = metric == "ms"
            observed, low, high = paired.resample(
                *values, seed=paired.SEED, percentage=times
            )
            yield {
                "profile": profile,
                "suite": suite,
                "metric": "time_saved_pct" if times else "code_gain_percentage_points",
                "functions": 24,
                "sizes": 2,
                "replicates": paired.DRAWS,
                "seed": paired.SEED,
                "observed": round(observed, 3),
                "p025": round(low, 3),
                "p975": round(high, 3),
            }


def validate_choice(rows, stem):
    practice = stem in ("practice", "interrupted")
    sizes = choice.EDIT_SIZES if stem == "functions" else confirm.SIZES
    if practice:
        sizes = SIZES
        require(len(rows) == (63 if stem == "interrupted" else 75), stem)
        if stem == "interrupted":
            require(
                [r["size"] for r in rows] == [n for n in SIZES for _ in range(25)][:63],
                stem,
            )
    else:
        require(len(rows) == len(sizes) * (97 if stem == "functions" else 27), stem)
    files = source_trials.collect()
    for n in sizes:
        series = by_size(rows, n)
        if practice:
            tasks = function_check.plan(n, files)
            if stem == "interrupted":
                tasks = list(tasks)[: len(series)]
            require(
                series[0]["reused"] == 0
                and all(x["salt"] == f"file-edit-{n}" for x in series),
                n,
            )
        elif stem == "functions":
            tasks = choice.edits(n, files)
        else:
            base, keys = recover(
                confirm.TRIAL, n, series[0]["lines"], series[0]["sha256"]
            )
            tasks = choice.writing(n, base, keys, reverse=stem == "reverse")
            if stem == "reverse":
                require(
                    series[0]["reused"] == 0
                    and all(r["salt"] == choice.REVERSED for r in series),
                    n,
                )
        for row, (key, turns, _, seed, limit, temp, answer, k) in zip(
            series, tasks, strict=True
        ):
            payload = json.dumps(turns, ensure_ascii=False).encode()
            require(
                row["kind"] == key
                and row["drafts"] == k
                and row["case"] == f"{n}-{key}-{temp}-{k}"
                and row["sha256"] == hashlib.sha256(payload).hexdigest()
                and row["expected"] == answer
                and row["seed"] == seed
                and row["temperature"] == temp
                and row["limit"] == limit,
                row["case"],
            )


def choice_summary(groups):
    for (arm, suite), rows in sorted(groups.items()):
        if suite not in ("writing", "functions"):
            continue
        if suite == "writing" and (arm, "reverse") in groups:
            reversed_rows = groups[arm, "reverse"]
            matched(
                sorted(rows, key=lambda r: r["case"]),
                sorted(reversed_rows, key=lambda r: r["case"]),
            )
            rows = rows + reversed_rows
        edits = suite == "functions"
        temps = (0,) if edits else (0, 0.7)
        widths = choice.WIDTHS if edits else (4, 3)
        sizes = choice.EDIT_SIZES if edits else confirm.SIZES
        for n in (*sizes, 0):
            for temp in temps:
                pool = [
                    x
                    for x in rows
                    if (not n or x["size"] == n)
                    and (x["kind"] != "load" if edits else x["expected"] is None)
                    and x["temperature"] == temp
                ]
                arms = {k: [x for x in pool if x["drafts"] == k] for k in widths}
                common = []
                for i, items in enumerate(zip(*arms.values(), strict=True)):
                    for field in (
                        "kind",
                        "input_tokens",
                        "temperature",
                        "seed",
                        "sha256",
                        "expected",
                    ):
                        require(len({x[field] for x in items}) == 1, field)
                    if len({x["reply"] for x in items}) == 1 and (
                        not edits or all(map(unfenced, items))
                    ):
                        common.append(i)
                for k, part in arms.items():
                    equal = [part[i] for i in common]
                    yield {
                        "profile": arm,
                        "suite": suite,
                        "temperature": temp,
                        "size": n or "pooled",
                        "drafts": k,
                        "cases": len(part),
                        "tokens": sum(x["generated"] for x in part),
                        "stream_tps": round(streaming(part), 3),
                        "total_s": round(total(part), 3),
                        "first_ms": round(median(map(first, part)), 2),
                        "capped": sum(x["finish"] == "length" for x in part),
                        "function_name": sum(map(same_name, part)) if edits else "",
                        "raw": sum(x["correct"] for x in part) if edits else "",
                        "code": sum(map(unfenced, part)) if edits else "",
                        "accepted": round(mean_steps(part), 3),
                        "same": len(equal),
                        "same_tps": round(streaming(equal), 3) if equal else "",
                        "same_s": round(total(equal), 3) if equal else "",
                        "minimum_reused": min(x["reused"] for x in part),
                    }


def boundary_pairs(groups, profile="aligned"):
    old = [r for r in groups[profile, "patches"] if r["drafts"] == 6]
    new = [
        r
        for tag in ("pilot", "follow")
        for r in groups[profile, tag]
        if r["layout"] == "separate"
    ]
    cases = [("initial", 65536, old, new)]
    for size in (32768, 65536):
        side = by_size(groups[profile, "second"], size)
        cases.append(
            (
                "additional",
                size,
                *(
                    [x for x in side if x["layout"] == mode]
                    for mode in ("plain", "separate")
                ),
            )
        )
    for label, n, left, right in cases:
        require(len(left) == len(right) == 24, label)
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            for field in ("kind", "seed", "expected", "drafts", "limit", "temperature"):
                require(a[field] == b[field], (label, field))
            if label == "additional":
                require(a["index"] == b["index"] == i, (label, i))
            yield {
                "pack": label,
                "size": n,
                "example": i + 1,
                "function": definition(a["expected"]),
                "case": a["kind"],
                "first": "one" if a["start"] < b["start"] else "two",
                "tokens_added": b["input_tokens"] - a["input_tokens"],
                **{
                    f"{tag}_{k}": v
                    for tag, row in zip(("one", "two"), (a, b), strict=True)
                    for k, v in {
                        "name": int(same_name(row)),
                        "raw": int(row["correct"]),
                        "code": int(unfenced(row)),
                        "emitted": int(emitted(row)),
                        "tokens": row["input_tokens"],
                        "reused": row["reused"],
                        "generated": row["generated"],
                        "ms": round(total([row]) * 1000, 3),
                    }.items()
                },
            }


def edit_summary(pairs):
    for study, n in (("initial", 65536), ("additional", 32768), ("additional", 65536)):
        cases = [r for r in pairs if r["pack"] == study and r["size"] == n]
        require(len(cases) == 24, (study, n))
        # For the interleaved trial skip a pair of functions: one file load
        # and the opposite order. This retains 11 examples of each order.
        timed = cases[2:] if study == "additional" else cases
        if study == "additional":
            require(sum(x["first"] == "one" for x in timed) == 11, n)
        yield {
            "pack": study,
            "size": n,
            "min_extra": min(x["tokens_added"] for x in cases),
            "max_extra": max(x["tokens_added"] for x in cases),
            "only_one": sum(x["one_code"] and not x["two_code"] for x in cases),
            "only_two": sum(x["two_code"] and not x["one_code"] for x in cases),
            "timed": len(timed),
            **{
                f"{tag}_{key}": sum(x[f"{tag}_{key}"] for x in cases)
                for tag in ("one", "two")
                for key in ("name", "raw", "code", "emitted")
            },
            **{
                f"{tag}_s": round(sum(x[f"{tag}_ms"] for x in timed) / 1000, 3)
                for tag in ("one", "two")
            },
        }


def patch_summary(groups):
    rows = {}
    for (arm, suite), requests in sorted(groups.items()):
        if suite not in ("patches", "extra"):
            continue
        for k in sorted({r["drafts"] for r in requests}):
            group = [r for r in requests if r["drafts"] == k]
            require((arm, k) not in rows and len(group) == 24, (arm, k))
            rows[arm, k] = group
    if not rows:
        return
    for (arm, k), group in rows.items():
        yield {
            "profile": arm,
            "drafts": k,
            "passed": sum(r["correct"] for r in group),
            "first_name_matches": sum(map(same_name, group)),
            "pass_without_fence": sum(map(unfenced, group)),
            "emitted": sum(map(emitted, group)),
            "capped": sum(r["finish"] == "length" for r in group),
            "cases": len(group),
            "all_tps": round(streaming(group), 3),
            "all_s": round(total(group), 3),
            "first_ms": round(median(map(first, group)), 2),
            "accepted_per_step": round(mean_steps(group), 4),
        }


def compare_files(old, new):
    matched(old, new)
    for a, b in zip(old, new, strict=True):
        yield {
            "case": a["case"],
            "size": a["size"],
            "input": a["input_tokens"],
            "position": a["kind"],
            "phase": a["phase"],
            "prefix": a["prefix"],
            "original_reused": a["reused"],
            "focus_reused": b["reused"],
            "original_ms": round(first(a), 2),
            "focus_ms": round(first(b), 2),
            "original_pass": int(a["correct"]),
            "focus_pass": int(b["correct"]),
            "expected": a["expected"],
            "original_response": a["reply"],
            "focus_response": b["reply"],
        }


def practice_summary(groups):
    for (arm, stem), series in sorted(groups.items()):
        if stem != "practice":
            continue
        baseline = "int8" if arm in {"copies8", "edge8"} else "followup"
        if arm == "output8":
            baseline = "edge8"
        original = groups[baseline, "practice"]
        matched(original, series)
        for n in (*SIZES, 0):
            pairs = [
                (x, y)
                for x, y in zip(original, series, strict=True)
                if y["kind"] != "load" and (not n or y["size"] == n)
            ]
            tasks = [y for x, y in pairs]
            stable = [(x, y) for x, y in pairs if unfenced(x) and unfenced(y)]
            yield {
                "profile": arm,
                "baseline": baseline,
                "size": n or "all",
                "edits": len(pairs),
                "raw": sum(y["correct"] for y in tasks),
                "code": sum(map(unfenced, tasks)),
                "emitted": sum(map(emitted, tasks)),
                "emitted_wrong": sum(emitted(y) and not unfenced(y) for y in tasks),
                "gain": sum(unfenced(y) and not unfenced(x) for x, y in pairs),
                "loss": sum(not unfenced(y) and unfenced(x) for x, y in pairs),
                "both": len(stable),
                "both_reference_s": round(total([x for x, y in stable]), 4),
                "both_candidate_s": round(total([y for x, y in stable]), 4),
                "all_s": round(total(tasks), 4),
                "tps": round(streaming(tasks), 3),
                "first_ms": round(median(map(first, tasks)), 2),
                "tokens": sum(y["generated"] for y in tasks),
                "stopped": sum(y["finish"] == "stop" for y in tasks),
            }


def writing_rates(groups):
    """Compare streams across servers on the same instructions."""
    for tag in (
        "reference",
        "aligned",
        "followup",
        "int8",
        "copies",
        "copies8",
        "edge",
        "edge8",
        "output8",
    ):
        if (tag, "confirm") not in groups:
            continue
        test = groups[tag, "confirm"]
        control = groups["followup", "confirm"]
        matched(control, test)
        for size in (*confirm.SIZES, 0):
            pairs = [
                (a, b)
                for a, b in zip(control, test, strict=True)
                if (not size or b["size"] == size) and b["expected"] is None
            ]
            a, b = zip(*pairs, strict=True)
            yield {
                "profile": tag,
                "input": size or "all",
                "tasks": len(b),
                "tps": round(streaming(b), 3),
                "greedy_tps": round(
                    streaming([r for r in b if not r["temperature"]]), 3
                ),
                "sampled_tps": round(streaming([r for r in b if r["temperature"]]), 3),
                "accepted": round(mean_steps(b), 4),
                "first_ms": round(median(map(first, b)), 3),
                "seconds": round(total(b), 3),
                "tokens": sum(r["generated"] for r in b),
                "stop": sum(r["finish"] == "stop" for r in b),
                "vs_followup_pct": round(100 * (streaming(b) / streaming(a) - 1), 3),
                "vs_followup_faster": sum(
                    x["decode_tps"] < y["decode_tps"] for x, y in pairs
                ),
                "vs_followup_same": sum(x["reply"] == y["reply"] for x, y in pairs),
            }


def tables(directory):
    """Rebuild the CSVs under the same topic folders as midrange/tables/."""
    overview = directory / "overview"
    hardware = directory / "hardware"
    attention = directory / "attention"
    page_copy = directory / "page-copy"
    prefix_reuse = directory / "prefix-reuse"
    file_rotation = directory / "file-rotation"
    file_chats = directory / "file-chats"
    growing_chats = directory / "growing-chats"
    chat_alignment = directory / "chat-alignment"
    project_layout = directory / "project-layout"
    project_switching = directory / "project-switching"
    function_edits = directory / "function-edits"
    source_drafts = directory / "source-drafts"
    completions = directory / "completions"

    groups = read_all()
    timing_paths = list(paths.summary(groups, DATA, require))
    if timing_paths:
        csv_file(file_rotation / "paths.csv", timing_paths)
    rotations = list(client_trials.observations(DATA, require))
    if rotations:
        csv_file(file_rotation / "terminal_projects.csv", rotations)
        csv_file(
            file_rotation / "terminal_project_summary.csv",
            client_trials.summary(DATA, rotations, require),
        )
    during_client = list(client_trials.during_smoke(DATA, require))
    if during_client:
        csv_file(file_rotation / "terminal_during.csv", during_client)
    partial = DATA / "focus8/incomplete.txt"
    if partial.exists():
        gpu_stats.check_stop(partial.with_suffix(".csv"), 67, 90, 53.09, 40.85)
        recorded = list(
            client_calls(partial, "focus8", groups["aligned", "main"], incomplete=True)
        )
        require(len(recorded) == 10 and recorded[0]["reused"] == 0, partial)
    terminal = []
    for package in CLIENTS:
        path = DATA / package / "client.txt"
        if path.is_file():
            terminal.extend(client_calls(path, package, groups["aligned", "main"]))
    if terminal:
        csv_file(overview / "client.csv", terminal)
        packages = {r["client"] for r in terminal}
        if all((DATA / name / "sensors.csv").exists() for name in packages):
            csv_file(
                hardware / "client_environment.csv",
                [gpu_stats.terminal_environment(name) for name in sorted(packages)],
            )
    if any(stem == "recopy" for arm, stem in groups):
        csv_file(
            overview / "recopy.csv",
            within_stats.transcription(groups, first, total, streaming, require),
        )
    if any(stem == "within" for arm, stem in groups):
        blocks = list(within_stats.pairs(groups, first, require))
        csv_file(page_copy / "within_pairs.csv", blocks)
        csv_file(page_copy / "within.csv", within_stats.summarize(blocks))
    if ("copies", "main") in groups:
        copies = list(copy_stats.observations(groups, matched, first))
        csv_file(page_copy / "copy_pairs.csv", copies)
        csv_file(page_copy / "copy_summary.csv", copy_stats.summary(copies))
    if (DATA / "copies/plan.check").exists():
        csv_file(page_copy / "copy_plan.csv", copy_stats.plans(require))
    for profile, page, suffix in (("edge", 576, ""), ("edge8", 1152, "8")):
        if (profile, "versions") in groups:
            csv_file(
                prefix_reuse / f"versions{suffix}.csv",
                (
                    {
                        "size": x["size"],
                        "step": x["step"],
                        "version": x["version"],
                        "page_start": (version_trial.length(x["size"]) - 1)
                        // page
                        * page,
                        "input": x["input_tokens"],
                        "reused": x["reused"],
                        "expected": x["expected"],
                        "reply": x["reply"].strip(),
                        "correct": x["correct"],
                        "first_ms": round(first(x), 2),
                    }
                    for x in groups[profile, "versions"]
                ),
            )
        if (profile, "endings") in groups:
            comparisons = list(endings(groups[profile, "endings"], page))
            csv_file(prefix_reuse / f"endings{suffix}.csv", comparisons)
            csv_file(
                prefix_reuse / f"ending_summary{suffix}.csv", ending_groups(comparisons)
            )
    if ("followup", "practice") in groups:
        csv_file(function_edits / "practice.csv", practice_summary(groups))
    if ("followup", "confirm") in groups:
        csv_file(overview / "writing_rates.csv", writing_rates(groups))
    csv_file(overview / "runs.csv", compare_runs(groups))
    cpu = DATA / "recent/token.cpu"
    if cpu.exists():
        csv_file(
            prefix_reuse / "tokenization.csv",
            input_stats.cpu(cpu, groups["recent", "source"]),
        )
    render = DATA / "recent/render.check"
    if render.exists():
        csv_file(prefix_reuse / "token_match.csv", token_match.check(render))
    offsets = list(offset_stats.summary(groups, matched, first, total, require))
    if offsets:
        csv_file(prefix_reuse / "offsets.csv", offsets)
    if any(stem == "inputs" for _, stem in groups):
        csv_file(prefix_reuse / "inputs.csv", input_stats.compare(groups, first, total))
    if all((arm, "inputs") in groups for arm in ("memo", "followup")):
        csv_file(
            prefix_reuse / "followup_width.csv", input_stats.by_miss(groups, first)
        )
        csv_file(
            prefix_reuse / "attribution.csv", input_stats.factors(groups, first, total)
        )
    if any(stem == "recall" for _, stem in groups):
        csv_file(file_chats / "recall.csv", recall_summary(groups))
    candidate = CLIENTS["focus"]
    if ("reference", "source") in groups and (candidate, "source") in groups:
        csv_file(overview / "files.csv", file_summary(groups))
        csv_file(
            overview / "source.csv",
            compare_files(groups["reference", "source"], groups[candidate, "source"]),
        )
    if ("reference", "confirm") in groups and ("aligned", "confirm") in groups:
        csv_file(
            overview / "confirm.csv",
            confirm_summary(
                groups["reference", "confirm"], groups["aligned", "confirm"]
            ),
        )
    if ("trio", "switches") in groups:
        csv_file(
            file_rotation / "switches.csv", switch_summary(groups["trio", "switches"])
        )
        csv_file(
            file_rotation / "switch_summary.csv",
            switches_by_policy(groups["trio", "switches"]),
        )
    if ("anchors", "interleaved") in groups:
        completed = groups["anchors", "interleaved"][:18]
        require(
            [x["policy"] for x in completed] == ["two"] * 9 + ["anchors"] * 9,
            "interleaved",
        )
        csv_file(
            file_rotation / "interleaved.csv",
            switches_by_policy(completed, ("two", "anchors")),
        )
    if ("anchors", "projects") in groups:
        csv_file(
            file_rotation / "projects.csv",
            switch_summary(groups["anchors", "projects"]),
        )
        csv_file(
            file_rotation / "project_summary.csv",
            switches_by_policy(groups["anchors", "projects"]),
        )
    if ("reference", "rotation") in groups and (candidate, "rotation") in groups:
        csv_file(file_rotation / "rotation.csv", rotation_summary(groups))
    if any(suite == "patches" for _, suite in groups):
        csv_file(function_edits / "patches.csv", patch_summary(groups))
    if any(suite == "pilot" for _, suite in groups):
        csv_file(function_edits / "boundary.csv", boundary_summary(groups))
    if any(suite in {"writing", "functions"} for _, suite in groups):
        csv_file(function_edits / "choice.csv", choice_summary(groups))
    if any(suite in {"examples", "transfer"} for _, suite in groups):
        changes = list(output_pairs(groups))
        csv_file(function_edits / "outputs.csv", changes)
        csv_file(function_edits / "output_summary.csv", output_summary(changes))
        csv_file(function_edits / "output_intervals.csv", output_intervals(changes))
    if ("aligned", "second") in groups:
        pairs = list(boundary_pairs(groups))
        csv_file(function_edits / "edit_pairs.csv", pairs)
        csv_file(function_edits / "edit_summary.csv", edit_summary(pairs))
        csv_file(function_edits / "paired.csv", paired.estimates(pairs))
    for (arm, suite), rows in groups.items():
        if suite == "main":
            matched(groups["reference", "main"], rows)
            if arm in {"dense", "tail"}:
                for a, b in zip(groups["reference", "main"], rows, strict=True):
                    require(a["reply"] == b["reply"], (arm, a["case"]))
        if suite == "widths":
            matched(groups["dense", "widths"], [r for r in rows if r["drafts"] != 7])
            initial = alone(by_size(groups[arm, "main"], 65536), "willow")
            base, _ = recover(4187, 65536, initial["lines"], initial["sha256"])
            for i, (key, suffix) in enumerate(
                (*workload.WRITING, ("copy", workload.SUFFIX))
            ):
                for r in select(rows, key):
                    answer = workload.REFERENCE if key == "copy" else None
                    inputs(
                        r, base + suffix, answer, 256, 0 if answer else 0.7, 11435 + i
                    )
        if suite == "edits":
            matched(groups["full", "edits"], rows)

    csv_file(
        overview / "main.csv",
        (
            r
            for (arm, suite), rows in groups.items()
            if suite == "main"
            for r in summarize_main(arm, rows)
        ),
    )
    csv_file(
        overview / "widths.csv",
        (
            r
            for (arm, suite), rows in groups.items()
            if suite == "widths"
            for r in summarize_widths(arm, rows)
        ),
    )
    csv_file(
        overview / "requests.csv",
        (
            r
            for (arm, suite), rows in groups.items()
            for r in summarize_requests(arm, suite, rows)
        ),
    )
    matched_workloads = list(index_stats.summary(groups, matched, first, total))
    if matched_workloads:
        csv_file(prefix_reuse / "file_index.csv", matched_workloads)
    span_stats.tables(
        groups, DATA, source_drafts, csv_file, first, total, unfenced, emitted
    )
    edit_stats.tables(DATA, source_drafts, csv_file)
    history_stats.tables(DATA, file_chats, csv_file)
    pair_stats.tables(DATA, file_chats, csv_file)
    root_stats.tables(groups, DATA, file_chats, csv_file, first, total)
    name_stats.tables(DATA, completions, csv_file)
    protect_stats.tables(DATA, file_chats, csv_file)
    begin_stats.tables(DATA, completions, csv_file)
    variants = list(frame_stats.summary(DATA))
    if variants:
        csv_file(completions / "reply_openings.csv", variants)
    early = DATA / "turns/partial-dialogue.jsonl"
    if early.is_file():
        dialogue_trial.validate(
            list(map(json.loads, early.read_text().splitlines())), require, partial=True
        )
    for cut, count in (("dialogue-build", 11), ("dialogue-build2", 1)):
        partial = DATA / cut / "partial-dialogue.jsonl"
        if partial.is_file():
            dialogue_trial.validate(
                list(map(json.loads, partial.read_text().splitlines())),
                require,
                prefix=count,
            )
    if ("dialogue", "dialogue") in groups:
        dialogue = list(
            dialogue_trial.pairs(groups["dialogue", "dialogue"], first, total)
        )
        csv_file(file_chats / "chat_dialogue.csv", dialogue)
        csv_file(
            file_chats / "chat_dialogue_summary.csv", dialogue_trial.summary(dialogue)
        )
    if ("turns", "turns") in groups:
        turns = list(turn_stats.pairs(groups["turns", "turns"], first, total))
        csv_file(file_chats / "chat_pairs.csv", turns)
        csv_file(file_chats / "chat_summary.csv", turn_stats.summary(turns))
        csv_file(file_chats / "chat_stability.csv", turn_stats.slices(turns))
        audit = DATA / "turns/tokenized.jsonl"
        if audit.is_file():
            tokens = list(map(json.loads, audit.read_text().splitlines()))
            csv_file(
                file_chats / "chat_tokens.csv",
                turn_stats.audit(groups["turns", "turns"], tokens),
            )
    shift_stats.tables(groups, DATA, file_rotation, csv_file, matched, first, total)
    shift_stats.during_tables(
        groups, DATA, file_rotation, csv_file, matched, first, total
    )
    power = list(board.summary(DATA, groups, total, require))
    if power:
        csv_file(hardware / "board.csv", power)
    timings = list(elapsed.summary(DATA, groups, total, require))
    if timings:
        csv_file(hardware / "elapsed.csv", timings)
    if (packed := DATA / "signature/packing.jsonl").is_file():
        csv_file(
            project_layout / "pack_times.csv", declaration_stats.pack_times(packed)
        )
    listing = DATA / "signature/listing"
    if (listing / "commands.jsonl").is_file():
        indexed_commands = list(declaration_stats.commands(listing))
        indexed_pairs = list(declaration_stats.pairs(indexed_commands))
        csv_file(project_layout / "declaration_commands.csv", indexed_commands)
        csv_file(project_layout / "declaration_pairs.csv", indexed_pairs)
        csv_file(
            project_layout / "declaration_summary.csv",
            declaration_stats.summary(indexed_commands, indexed_pairs),
        )
    if ((body := DATA / "signature/body") / "commands.jsonl").is_file():
        body_commands = list(declaration_stats.body_commands(body))
        body_pairs = list(declaration_stats.pairs(body_commands, body=True))
        csv_file(project_layout / "body_commands.csv", body_commands)
        csv_file(project_layout / "body_pairs.csv", body_pairs)
        csv_file(
            project_layout / "body_summary.csv",
            declaration_stats.summary(body_commands, body_pairs, body=True),
        )
    if ((locate := DATA / "signature/locate") / "commands.jsonl").is_file():
        locate_commands = list(declaration_stats.locate_commands(locate))
        locate_pairs = list(declaration_stats.locate_pairs(locate_commands))
        csv_file(project_layout / "locate_commands.csv", locate_commands)
        csv_file(project_layout / "locate_pairs.csv", locate_pairs)
        csv_file(
            project_layout / "locate_summary.csv",
            declaration_stats.locate_summary(locate_commands, locate_pairs),
        )
    rooms = [DATA / arm / "growing" for arm in ("room88", "room90")]
    if all((d / "commands.jsonl").is_file() for d in rooms):
        logs = [list(growing_stats.commands(d)) for d in rooms]
        csv_file(
            growing_chats / "growing_commands.csv",
            (
                {"profile": d.parent.name, **r}
                for d, history in zip(rooms, logs, strict=True)
                for r in history
            ),
        )
        growing = list(growing_stats.pairs(*logs))
        csv_file(growing_chats / "growing_pairs.csv", growing)
        csv_file(growing_chats / "growing_summary.csv", growing_stats.summary(growing))
        if (late := DATA / "roomstep/growing/final.check").is_file():
            refreshed = list(growing_stats.commands(late.parent))
            csv_file(growing_chats / "growing_final_commands.csv", refreshed)
            # The audit counts only turns that pass the file-size gate.
            eligible_turns = [
                {**x, "size": 65536} for x in refreshed if x["paths"] != ""
            ]
            csv_file(
                growing_chats / "growing_final_refresh.csv",
                mixed_stats.final_refresh(late.parent, eligible_turns),
            )
            checked = list(growing_stats.pairs(logs[0], refreshed))
            csv_file(
                growing_chats / "growing_final_pairs.csv",
                (
                    {k.replace("more_", "last_"): v for k, v in x.items()}
                    for x in checked
                ),
            )
            csv_file(
                growing_chats / "growing_final_summary.csv",
                growing_stats.summary(checked, "refresh"),
            )
        follow = DATA / "follow90/growing"
        if (follow / "commands.jsonl").is_file():
            extended = list(growing_stats.commands(follow))
            compared = list(growing_stats.pairs(logs[1], extended))
            csv_file(growing_chats / "extended_commands.csv", extended)
            csv_file(
                growing_chats / "extended_pairs.csv",
                (
                    {k.replace("more_", "extended_"): v for k, v in x.items()}
                    for x in compared
                ),
            )
            csv_file(
                growing_chats / "extended_summary.csv",
                growing_stats.summary(compared, "extended"),
            )
            latest_dir = DATA / "turn90/growing"
            if (latest_dir / "commands.jsonl").is_file():
                latest = list(growing_stats.commands(latest_dir))
                turns = list(growing_stats.pairs(extended, latest))
                csv_file(growing_chats / "latest_commands.csv", latest)
                csv_file(
                    growing_chats / "latest_pairs.csv",
                    (
                        {k.replace("more_", "latest_"): v for k, v in x.items()}
                        for x in turns
                    ),
                )
                csv_file(
                    growing_chats / "latest_summary.csv",
                    growing_stats.summary(turns, "latest"),
                )
                stable_dir = DATA / "prior90/growing"
                if (stable_dir / "commands.jsonl").is_file():
                    guarded = list(growing_stats.commands(stable_dir))
                    steps = list(growing_stats.pairs(latest, guarded))
                    csv_file(growing_chats / "marker_commands.csv", guarded)
                    csv_file(growing_chats / "marker_pairs.csv", steps)
                    csv_file(
                        growing_chats / "marker_summary.csv",
                        growing_stats.summary(steps, "marker"),
                    )
        audits = []
        for profile in ("room90", "follow90", "turn90", "prior90"):
            folder = DATA / profile / "growing"
            if (folder / "tokens.jsonl").is_file():
                audits.extend(
                    growing_stats.token_boundaries(
                        folder, list(growing_stats.commands(folder))
                    )
                )
        if audits:
            csv_file(growing_chats / "marker_tokens.csv", audits)
        fixed_profiles = ("fixedbase", "fixedfile", "fixedturn")
        if all(
            (DATA / arm / "growing/commands.jsonl").is_file() for arm in fixed_profiles
        ):
            replay = {
                name: list(growing_stats.commands(DATA / name / "growing"))
                for name in fixed_profiles
            }
            csv_file(
                growing_chats / "fixed_commands.csv",
                ({"profile": name, **r} for name, rows in replay.items() for r in rows),
            )
            csv_file(
                growing_chats / "fixed_summary.csv",
                (
                    {"profile": name, **row}
                    for name, rows in replay.items()
                    for row in growing_stats.fixed_summary(logs[1], rows)
                ),
            )
            csv_file(
                growing_chats / "fixed_pairs.csv",
                (
                    {"baseline": a, "treatment": b, **row}
                    for a, b in (("fixedbase", "fixedfile"), ("fixedfile", "fixedturn"))
                    for row in growing_stats.pairs(replay[a], replay[b])
                ),
            )
    alignments = ("alignend", "alignsafe")
    if all((DATA / name / "alignment/tokens.jsonl").is_file() for name in alignments):
        arms = {
            name: alignment_stats.inspect(DATA / name / "alignment")
            for name in alignments
        }
        for column, label in enumerate(("commands", "tokens")):
            csv_file(
                chat_alignment / f"alignment_{label}.csv",
                (
                    {"profile": name, **row}
                    for name, run in arms.items()
                    for row in run[column]
                ),
            )
        csv_file(
            chat_alignment / "alignment_pairs.csv", alignment_stats.pairs(arms.values())
        )
        csv_file(
            chat_alignment / "alignment_summary.csv",
            (
                row
                for name, run in arms.items()
                for row in alignment_stats.summary(name, *run)
            ),
        )
        for extra in ("alignkey", "alignwrite"):
            folder = DATA / extra / "alignment"
            if (folder / "tokens.jsonl").is_file():
                arms[extra] = alignment_stats.inspect(folder)
                for label, rows in zip(
                    ("commands", "tokens"), arms[extra], strict=True
                ):
                    csv_file(chat_alignment / f"{extra}_{label}.csv", rows)
                previous = "alignsafe" if extra == "alignkey" else "alignkey"
                csv_file(
                    chat_alignment / f"{extra}_pairs.csv",
                    alignment_stats.pairs((arms[previous], arms[extra])),
                )
        csv_file(
            chat_alignment / "key_offsets.csv",
            (
                row
                for name, (_, transitions) in arms.items()
                for row in alignment_stats.key_offsets(name, transitions)
            ),
        )
    returning = {}
    for name in ("return90", "return91", "turn91"):
        folder = DATA / name / "returning"
        if (folder / "tokens.jsonl").is_file():
            returning[name] = list(growing_stats.commands(folder))
    if returning:
        reference = list(growing_stats.commands(DATA / "prior90/growing"))
        csv_file(
            growing_chats / "return_commands.csv",
            (
                {"profile": name, **row}
                for name, rows in returning.items()
                for row in rows
            ),
        )
        csv_file(
            growing_chats / "return_tokens.csv",
            (
                row
                for name, rows in returning.items()
                for row in growing_stats.token_boundaries(
                    DATA / name / "returning", rows
                )
            ),
        )
        csv_file(
            growing_chats / "return_summary.csv",
            (
                row
                for name, rows in returning.items()
                for row in growing_stats.returning_summary(name, rows, reference)
            ),
        )
        for name, rows in returning.items():
            original = name == "return90"
            csv_file(
                growing_chats / f"{name}_pairs.csv",
                growing_stats.returning_pairs(
                    DATA / ("prior90/growing" if original else "return90/returning"),
                    reference if original else returning["return90"],
                    DATA / name / "returning",
                    rows,
                ),
            )
        if "turn91" in returning:
            csv_file(
                growing_chats / "turn91_hint_pairs.csv",
                growing_stats.returning_pairs(
                    DATA / "return91/returning",
                    returning["return91"],
                    DATA / "turn91/returning",
                    returning["turn91"],
                ),
            )
    placed = DATA / "arrange/order"
    if (placed / "commands.jsonl").is_file():
        layout_commands = list(arrange_stats.commands(placed))
        layout_pairs = list(arrange_stats.pairs(layout_commands))
        csv_file(project_layout / "arrange_commands.csv", layout_commands)
        csv_file(project_layout / "arrange_pairs.csv", layout_pairs)
        csv_file(
            project_layout / "arrange_summary.csv", arrange_stats.summary(layout_pairs)
        )
    joined = DATA / "joined/order"
    if (joined / "commands.jsonl").is_file():
        paired_commands = list(arrange_stats.joined_commands(joined))
        indexed_edits = list(arrange_stats.pairs(paired_commands, joined=True))
        csv_file(project_layout / "joined_commands.csv", paired_commands)
        csv_file(project_layout / "joined_pairs.csv", indexed_edits)
        csv_file(
            project_layout / "joined_summary.csv",
            arrange_stats.summary(indexed_edits, joined=True),
        )
        csv_file(
            project_layout / "joined_repeat.csv",
            arrange_stats.repeat(layout_commands, paired_commands),
        )
    limited = []
    comparisons = []
    for size in mixed_stats.trial.SIZES:
        folder = DATA / "recheck" / f"n{size}"
        if (folder / "commands.jsonl").is_file():
            series = list(mixed_stats.repeats(folder, size=size))
            limited.extend(series)
            comparisons.extend(mixed_stats.recheck_pairs(series))
    if limited:
        csv_file(project_switching / "recheck_commands.csv", limited)
        csv_file(project_switching / "recheck_pairs.csv", comparisons)
        csv_file(
            project_switching / "recheck_summary.csv",
            mixed_stats.recheck_summary(comparisons),
        )
    if (DATA / "focus-mixed/repeat/commands.jsonl").is_file():
        csv_file(
            project_switching / "repeat_questions.csv",
            mixed_stats.repeats(DATA / "focus-mixed/repeat"),
        )
    if (DATA / "focus-mixed/switch/commands.jsonl").is_file():
        alternating = list(mixed_stats.read(DATA / "focus-mixed/switch"))
        if (cut := DATA / "focus-ready/cut/commands.jsonl").is_file():
            csv_file(
                project_switching / "mixed_cut.csv",
                mixed_stats.compare_cut(cut.parent, alternating),
            )
        csv_file(project_switching / "mixed_commands.csv", alternating)
        csv_file(project_switching / "mixed_pairs.csv", mixed_stats.pairs(alternating))
        csv_file(
            project_switching / "mixed_summary.csv", mixed_stats.summary(alternating)
        )
        if (final := DATA / "laststep/switch/final.check").is_file():
            brief = list(mixed_stats.read(final.parent))
            comparisons = list(mixed_stats.pool_comparison(alternating, brief))
            csv_file(
                project_switching / "laststep_refresh.csv",
                mixed_stats.final_refresh(final.parent, brief),
            )
            csv_file(project_switching / "laststep_commands.csv", brief)
            csv_file(
                project_switching / "laststep_pairs.csv",
                (
                    {k.replace("more_", "last_"): v for k, v in x.items()}
                    for x in comparisons
                ),
            )
            csv_file(
                project_switching / "laststep_summary.csv", mixed_stats.summary(brief)
            )
        if (wider := DATA / "pool90/switch/commands.jsonl").is_file():
            other = list(mixed_stats.read(wider.parent))
            comparisons = list(mixed_stats.pool_comparison(alternating, other))
            csv_file(project_switching / "pool_commands.csv", other)
            csv_file(project_switching / "pool_pairs.csv", comparisons)
            csv_file(
                project_switching / "pool_summary.csv",
                mixed_stats.pool_summary(comparisons),
            )
            if (small := DATA / "head2/switch/commands.jsonl").is_file():
                grouped = list(mixed_stats.read(small.parent))
                compared = mixed_stats.pool_comparison(other, grouped)
                csv_file(project_switching / "head_commands.csv", grouped)
                csv_file(
                    project_switching / "head_pairs.csv",
                    (
                        {
                            k.replace("base_", "four_").replace("more_", "two_"): v
                            for k, v in x.items()
                        }
                        for x in compared
                    ),
                )
                csv_file(
                    project_switching / "head_summary.csv",
                    (
                        {"kv_heads": width, **row}
                        for width, commands in ((4, other), (2, grouped))
                        for row in mixed_stats.summary(commands)
                    ),
                )
            if (again := DATA / "pool88/switch/commands.jsonl").is_file():
                second = list(mixed_stats.read(again.parent))
                consistency = list(mixed_stats.pool_comparison(alternating, second))
                csv_file(
                    project_switching / "pool_repeat.csv",
                    (
                        {
                            k.replace("base_", "first_").replace("more_", "second_"): v
                            for k, v in x.items()
                        }
                        for x in consistency
                    ),
                )
                csv_file(
                    project_switching / "pool_repeat_summary.csv",
                    mixed_stats.pool_summary(
                        list(mixed_stats.pool_comparison(second, other))
                    ),
                )
    if (DATA / "pool88/rotated/commands.jsonl").is_file() and (
        DATA / "pool90/rotated/commands.jsonl"
    ).is_file():
        varied = [
            list(mixed_stats.read(DATA / name / "rotated", rotated=True))
            for name in ("pool88", "pool90")
        ]
        pairs = list(mixed_stats.pool_comparison(*varied, rotated=True))
        csv_file(
            project_switching / "rotated_commands.csv",
            (
                {"profile": name, **r}
                for name, results in zip(("pool88", "pool90"), varied, strict=True)
                for r in results
            ),
        )
        csv_file(project_switching / "rotated_pairs.csv", pairs)
        csv_file(
            project_switching / "rotated_summary.csv",
            mixed_stats.pool_summary(pairs, rotated=True),
        )
        if (rotated_final := DATA / "laststep/rotated/final.check").is_file():
            extra = list(mixed_stats.read(rotated_final.parent, rotated=True))
            compared = mixed_stats.pool_comparison(varied[0], extra, rotated=True)
            csv_file(project_switching / "final_rotated_commands.csv", extra)
            csv_file(
                project_switching / "final_rotated_pairs.csv",
                (
                    {k.replace("more_", "last_"): v for k, v in x.items()}
                    for x in compared
                ),
            )
            csv_file(
                project_switching / "final_rotated_refresh.csv",
                mixed_stats.final_refresh(rotated_final.parent, extra),
            )
            csv_file(
                project_switching / "final_rotated_summary.csv",
                mixed_stats.summary(extra, rotated=True),
            )
    if (DATA / "focus-ready/typing.jsonl").is_file():
        chats = list(preload_stats.commands(DATA / "focus-ready"))
        csv_file(overview / "typing_commands.csv", chats)
        csv_file(overview / "typing_pairs.csv", preload_stats.pairs(chats))
        csv_file(
            overview / "typing_cache.csv",
            preload_stats.receipts(DATA / "focus-ready", chats),
        )
    if ("rows16", "rows") in groups:
        collected = groups["rows16", "rows"]
        csv_file(
            attention / "row_counts.csv",
            rows_stats.receipts(DATA / "rows16/rows.check", collected),
        )
        compared = list(rows_stats.pairs(collected))
        csv_file(attention / "row_pairs.csv", compared)
        csv_file(attention / "row_savings.csv", rows_stats.summary(compared))
    if ("output8", "practice") in groups:
        csv_file(
            source_drafts / "draft_vocabulary.csv",
            output_rows.comparisons(
                groups, "edge8", "output8", matched, require, total, unfenced, streaming
            ),
        )
    gpu_stats.tables(hardware, attention, csv_file)
    print(sum(map(len, groups.values())), "requests in", len(groups), "traces")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out",
        type=Path,
        default=HERE / "tables",
        help="Directory for topic folders (default: midrange/tables)",
    )
    tables(p.parse_args().out)
