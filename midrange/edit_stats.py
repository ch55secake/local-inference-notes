"""Replay the new Python command pairs separately from the development set."""

import json
from hashlib import sha256
from statistics import median

import begin_cases
import begin_trial
import board
import edit_cases
import edit_session
import elapsed
import name_trial
import paired
import source_trials
import span_stats
import target
import try_edit
from report import require


def designs(examples, session, panel=None):
    if panel:
        for n in begin_trial.SIZES:
            schedule = name_trial.schedule if panel == "cache" else begin_trial.schedule
            yield n, schedule(examples, n)
        return
    if session is None:
        for n in try_edit.SIZES:
            yield n, try_edit.plan(n, examples)
        return
    block, mode = session
    planned = edit_session.schedule(try_edit.SIZES, try_edit.PRIME, examples, block)
    for n in try_edit.SIZES[:: 1 if block == 0 else -1]:
        tasks = []
        for _ in range(len(examples) + 1):
            size, case = next(planned)
            require(size == n, "session file order")
            tasks.append((case, 0, 0, mode))
        yield n, tasks
    require(next(planned, None) is None, "session length")


def read(folder, session=None, *, panel=None, proposal_width=7):
    if session and panel:
        raise ValueError("Choose one trial design")
    examples = (
        begin_cases.cases()
        if panel in ("fresh", "name", "fast", "cache")
        else list(edit_cases.cases())
    )
    namespace = (
        "opening-fresh"
        if panel in ("name", "fast")
        else f"opening-{panel}"
        if panel
        else "editor"
    )
    files = source_trials.collect()
    rows = list(map(json.loads, (folder / "client.jsonl").read_text().splitlines()))
    paired_count = 2 if session is None else 1
    require(len(rows) == paired_count * (len(examples) + 1) * 3, "terminal edits")
    observations = iter(rows)
    routes = iter((folder / "routes.check").read_text().splitlines())
    switched = iter((folder / "fallback.check").read_text().splitlines())
    for n, design in designs(examples, session, panel):
        doc = source_trials.archive(n, files)
        digest = sha256(doc.encode()).hexdigest()
        for case, turn, slot, mode in design:
            row = next(observations)
            label = case["id"]
            require(case["source"] not in doc and case["expected"] not in doc, label)
            if mode == "begun" or panel == "cache":
                prefix = case["source"].split("(", 1)[0].rstrip() + (
                    "" if panel in ("name", "fast", "cache") else "("
                )
                require(row["reply"].startswith(prefix), label)
            require(
                (row["size"], row["case"], row["turn"], row["slot"], row["mode"])
                == (n, label, turn, slot, mode),
                label,
            )
            require(
                row["group"] == f"{namespace}-{n}-{slot}"
                and row["project_sha256"] == digest
                and row["source_sha256"] == sha256(case["source"].encode()).hexdigest()
                and row["instruction"] == case["instruction"],
                label,
            )
            require(
                abs(row["input"] - n) < 2048
                and 0 <= row["reused"] < row["input"]
                and row["reused"] % 64 == 0
                and (label != "load" or row["reused"] == 0)
                and 0 < row["output"] <= 768
                and row["finish"] in ("stop", "length")
                and 0
                < row["first_token_ms"]
                <= row["first_text_ms"]
                <= row["client_s"] * 1000 + 1
                and row["client_s"] <= row["command_s"] + 0.001
                and 0 <= row["checks_s"] < 600,
                label,
            )
            lookups = neural = None
            if mode == "source" or panel:
                width, count = map(int, next(routes).split())
                lookups, neural = map(int, next(switched).split())
                require(
                    width == proposal_width
                    and count == lookups
                    and count > 0
                    and neural >= 0
                    and (neural == 0 or count >= 12),
                    label,
                )
            try:
                target.function_only(case["source"], row["reply"], row["finish"])
                passes = True
            except ValueError:
                passes = False
            exact = (
                row["finish"] == "stop"
                and target.unfence(row["reply"]) == case["expected"]
            )
            require(not exact or passes, label)
            yield {
                **row,
                "accepted": int(passes),
                "correct": int(exact),
                "lookups": lookups,
                "fallback": neural,
            }
    require(
        next(routes, None) is None and next(switched, None) is None,
        "extra source requests",
    )
    samples = board.samples(folder / "stage.gpu", require)
    duration = sum(r["command_s"] + r["checks_s"] for r in rows)
    require(abs(samples[-1][0] - samples[0][0] - duration) < 2, "command totals")


def compare(rows):
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        a, b = sorted((left, right), key=lambda r: r["mode"])
        require(
            a["case"] == b["case"]
            and a["size"] == b["size"]
            and a["input"] == b["input"]
            and a["slot"] != b["slot"]
            and a["turn"] != b["turn"]
            and a["mode"] != b["mode"],
            a["case"],
        )
        fields = {
            "size": a["size"],
            "function": a["case"],
            "input": a["input"],
            "source_first": int(b["turn"] == 0),
            "same_reply": int((a["reply"], a["finish"]) == (b["reply"], b["finish"])),
            "same_reuse": int(a["reused"] == b["reused"]),
            "source_calls": b["lookups"],
            "fallback_calls": b["fallback"],
        }
        for row in (a, b):
            for key in (
                "reused",
                "first_text_ms",
                "output",
                "correct",
                "accepted",
                "client_s",
                "command_s",
                "checks_s",
            ):
                fields[row["mode"] + "_" + key] = row[key]
        yield fields


def summary(pairs):
    for n in (*try_edit.SIZES, 0):
        eligible = [r for r in pairs if not n or r["size"] == n]
        tests = [r for r in eligible if r["function"] != "load"]
        require(len(tests) == (12 if n else 36), n)
        out = {
            "size": n or "all",
            "pairs": len(tests),
            "same_reuse": sum(r["same_reuse"] for r in tests),
            "same_reply": sum(r["same_reply"] for r in tests),
            "switched": sum(r["fallback_calls"] > 0 for r in tests),
            "wins": sum(r["source_command_s"] < r["neural_command_s"] for r in tests),
        }
        totals = []
        both = [r for r in tests if r["source_correct"] and r["neural_correct"]]
        out["both_correct"] = len(both)
        for mode in ("neural", "source"):

            def sum_field(key, rows=tests, mode=mode):
                return round(sum(r[mode + "_" + key] for r in rows), 6)

            out[mode + "_correct"] = sum_field("correct")
            out[mode + "_wrong_emitted"] = sum_field("accepted") - sum_field("correct")
            out[mode + "_tokens"] = sum_field("output")
            out[mode + "_first_ms"] = median(r[mode + "_first_text_ms"] for r in tests)
            out[mode + "_load_s"] = sum_field(
                "command_s", [r for r in eligible if r["function"] == "load"]
            )
            out[mode + "_client_s"] = sum_field("client_s")
            out[mode + "_command_s"] = sum_field("command_s")
            out[mode + "_checks_s"] = sum_field("checks_s")
            out[mode + "_exact_pairs_s"] = sum_field("command_s", both)
            names = sorted({r["function"] for r in tests})
            require(len(names) == 12, "terminal functions")
            totals.append(
                [
                    sum_field("command_s", [r for r in tests if r["function"] == name])
                    for name in names
                ]
            )
        for k, v in zip(
            ("saved_pct", "p025", "p975"),
            paired.resample(*totals, seed=930112, percentage=True),
            strict=True,
        ):
            out[k] = round(v, 2)
        yield out


FAST = (("fast7", 7), ("focus-fast", 13))


def fast_read(folder, width):
    """Check the terminal's two-sided priority and the actual proposals used."""
    manifests = folder.parents[1] / "snapshots/manifests.json"
    expected = json.loads(manifests.read_text())["focus-fast"]
    require(
        (folder / "manifest.txt").read_text().strip() == expected + "  SHA256SUMS",
        folder,
    )
    rows = list(read(folder, proposal_width=width))
    requests = [
        {
            **r,
            "input_tokens": r["input"],
            "keep_file": 1,
            "phase": "load" if r["case"] == "load" else "edit",
        }
        for r in rows
    ]
    receipts = span_stats.active_files(folder.name, folder, requests)
    gates = elapsed.read_checks(folder / "client-gaps.txt", require)
    for r, receipt, gate in zip(rows, receipts, gates, strict=True):
        require(
            gate.case == f"{r['size']}-{r['slot']}-{r['case']}-{r['mode']}"
            and gate.seconds <= r["checks_s"] + 0.001,
            gate.case,
        )
        yield {
            **r,
            "active_files": receipt["active"],
            "file_boundary": receipt["boundary"],
        }


def fast_timings(folder, rows):
    """Count six opening commands and all checks, including any CI holds."""
    gates = elapsed.read_checks(folder / "client-gaps.txt", require)
    command = sum(r["command_s"] for r in rows)
    waits = sum(r["checks_s"] for r in rows)
    cooling = sum(g.seconds for g in gates if g.waits)
    total = command + waits
    for i, (r, g) in enumerate(zip(rows, gates, strict=True)):
        if i:
            previous = rows[i - 1]
            require(
                g.start - gates[i - 1].start
                >= previous["command_s"] + previous["checks_s"] - 0.002,
                r["case"],
            )
    require(
        abs(
            gates[-1].start
            + rows[-1]["checks_s"]
            + rows[-1]["command_s"]
            - gates[0].start
            - total
        )
        < 2,
        folder,
    )
    return {
        "profile": folder.name,
        "commands": len(rows),
        "edit_s": round(sum(r["command_s"] for r in rows if r["case"] != "load"), 4),
        "load_s": round(sum(r["command_s"] for r in rows if r["case"] == "load"), 4),
        "cooling_s": round(cooling, 4),
        "other_checks_s": round(waits - cooling, 4),
        "commands_and_checks_s": round(total, 4),
    }


def width_changes(a, b):
    """Only compare times on identical input, cache hits, output and stop."""
    for x, y in zip(a, b, strict=True):
        require(
            all(
                x[k] == y[k]
                for k in (
                    "size",
                    "case",
                    "turn",
                    "slot",
                    "mode",
                    "project_sha256",
                    "source_sha256",
                    "instruction",
                    "group",
                    "input",
                )
            ),
            x["case"],
        )
        if x["case"] == "load":
            continue
        same = x["reply"] == y["reply"] and x["finish"] == y["finish"]
        yield {
            "size": x["size"],
            "function": x["case"],
            "mode": x["mode"],
            "same_reply": int(same),
            "matched": int(
                same and x["output"] == y["output"] and x["reused"] == y["reused"]
            ),
            **{
                f"{key}_{width}": r[key]
                for key in ("correct", "output", "reused", "command_s", "first_text_ms")
                for width, r in ((7, x), (13, y))
            },
        }


def tables(root, directory, csv_file):
    trials = []
    summaries = []
    timings = []
    widths = {}
    for name, width in FAST:
        folder = root / name
        if not (folder / "client.jsonl").is_file():
            continue
        widths[width] = list(fast_read(folder, width))
        timings.append(fast_timings(folder, widths[width]))
        paired_rows = list(compare(widths[width]))
        trials.extend({"profile": name, "width": width, **r} for r in paired_rows)
        summaries.extend(
            {"profile": name, "width": width, **r} for r in summary(paired_rows)
        )
    if trials:
        csv_file(directory / "fast_terminal.csv", trials)
        csv_file(directory / "fast_terminal_totals.csv", timings)
        if len(widths) == 2:
            csv_file(
                directory / "terminal_widths.csv", width_changes(widths[7], widths[13])
            )
        csv_file(directory / "fast_terminal_summary.csv", summaries)
    folder = root / "focus-edit"
    if (folder / "client.jsonl").is_file():
        pairs = list(compare(list(read(folder))))
        csv_file(directory / "terminal_edits.csv", pairs)
        csv_file(directory / "terminal_edit_summary.csv", summary(pairs))
        sessions = session_rows(root)
        if sessions:
            csv_file(directory / "edit_sessions.csv", session_summary(sessions))
            comparisons = list(session_pairs(sessions))
            if comparisons:
                csv_file(directory / "session_commands.csv", comparisons)


def session_rows(root):
    sessions = []
    for block in edit_session.BLOCKS:
        order = edit_session.MODES if block == 0 else edit_session.MODES[::-1]
        for mode in order:
            folder = root / f"session{block}-{mode}"
            if not (folder / "client.jsonl").is_file():
                continue
            require(
                (root / "focus-edit/manifest.txt").read_bytes()
                == (folder / "manifest.txt").read_bytes(),
                "session package",
            )
            rows = list(read(folder, (block, mode)))
            begin = rows[0]["epoch"]
            end = 0
            for row in rows:
                require(begin == row["epoch"], "one measurement origin")
                delta = row["elapsed_s"] - end - row["command_s"] - row["checks_s"]
                require(-0.00001 <= delta < 0.5, "time outside client")
                end = row["elapsed_s"]
            sessions.append((block, mode, folder, rows))
    if len(sessions) == 4:
        starts = [rows[0]["epoch"] for _, _, _, rows in sessions]
        require(starts == sorted(set(starts)), "session order")
    return sessions


def session_summary(sessions):
    for block, mode, folder, rows in sessions:
        cold = [r for r in rows if r["case"] == "load"]
        edits = [r for r in rows if r["case"] != "load"]
        start = rows[0]["epoch"]
        wall = rows[-1]["elapsed_s"]
        samples = board.samples(folder / "stage.gpu", require)
        require(
            abs(samples[0][0] - start) < 1 and abs(samples[-1][0] - (start + wall)) < 1,
            folder,
        )
        joules, beyond = board.integrate(samples, start, start + wall)
        require(beyond < 2, "GPU samples")
        yield {
            "block": block,
            "mode": mode,
            "opens": len(cold),
            "opens_correct": sum(r["correct"] for r in cold),
            "edits": len(edits),
            "correct": sum(r["correct"] for r in edits),
            "wrong_emitted": sum(r["accepted"] - r["correct"] for r in edits),
            "tokens": sum(r["output"] for r in edits),
            "switches": sum(bool(r["fallback"]) for r in edits),
            "opens_s": round(sum(r["command_s"] for r in cold), 6),
            "edits_s": round(sum(r["command_s"] for r in edits), 6),
            "checks_s": round(sum(r["checks_s"] for r in rows), 6),
            "elapsed_s": wall,
            "board_wh": round(joules / 3600, 5),
        }


def session_pairs(sessions):
    trials = {(block, mode): rows for block, mode, _, rows in sessions}
    for block in edit_session.BLOCKS:
        if any((block, mode) not in trials for mode in edit_session.MODES):
            continue
        series = [trials[block, mode] for mode in edit_session.MODES]
        for i, (a, b) in enumerate(zip(*series, strict=True)):
            for key in (
                "case",
                "size",
                "input",
                "instruction",
                "project_sha256",
                "source_sha256",
            ):
                require(a[key] == b[key], a["case"])
            yield {
                "block": block,
                "visit": i + 1,
                "size": a["size"],
                "case": a["case"],
                "same_reply": int(
                    (a["reply"], a["finish"]) == (b["reply"], b["finish"])
                ),
                "same_reuse": int(a["reused"] == b["reused"]),
                **{
                    r["mode"] + "_" + k: r[k]
                    for r in (a, b)
                    for k in ("correct", "reused", "command_s", "checks_s", "elapsed_s")
                },
            }
