"""Score the complete function, including the optional supplied opening."""

import json
import math
import random
from hashlib import sha256
from pathlib import Path
from statistics import median

import begin_cases
import begin_tokens
import begin_trial
import edit_cases
import edit_stats
import paired
import source_trials
import target
from report import require

HERE = Path(__file__).resolve().parent


def render_checks(root, name_only=False):
    """Rebuild the Qwen user and generation markers from the offline inputs."""
    captured = root / ("name-fresh" if name_only else "begin-fresh") / "tokenizer.jsonl"
    data = list(map(json.loads, captured.read_text().splitlines()))
    require(len(data) == 114, "tokenizer renderings")
    rows = iter(data)
    files = source_trials.collect()
    lookup = {}
    for panel, cases in (
        ("pilot", list(edit_cases.cases())),
        ("fresh", begin_cases.cases()),
    ):
        for n in begin_trial.SIZES:
            base = source_trials.archive(n, files) + "\n\n"
            for case in (begin_trial.OPEN, *cases):
                row = next(rows)
                key = (panel, n, case["id"])
                request = (
                    case["source"] + "\n\n" + case["instruction"] + begin_tokens.SUFFIX
                )
                text = "".join(
                    "<|im_start|>user\n" + value.strip() + "<|im_end|>\n"
                    for value in (base, request)
                )
                text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                require(
                    (row["panel"], row["size"], row["case"]) == key
                    and row["prefix"]
                    == case["source"].split("(", 1)[0].rstrip()
                    + ("" if name_only else "(")
                    and sha256((base + request).encode()).hexdigest() == row["hash"]
                    and sha256(text.encode()).hexdigest() == row["rendered"]
                    and row["shared"] == row["free"]
                    and row["begun"] - row["free"] in ((2, 3) if name_only else (3, 4)),
                    key,
                )
                lookup[key] = row
    require(len(lookup) == len(data), "duplicate prompt")
    return lookup


def dirname(panel):
    return {"fast": "focus-name", "name": "name-fresh"}.get(panel, "begin-" + panel)


def read(root, panel):
    short = panel in ("name", "fast")
    tokens = render_checks(root, short)
    folder = root / dirname(panel)
    require(
        (folder / "manifest.txt").read_bytes()
        == (
            b"b0dad240e8b1fdc9bfac0a8c927569ff1c6b229df3d4e92ad9e0e9f80c926707  SHA256SUMS\n"
            if panel == "fast"
            else (root / "focus-edit/manifest.txt").read_bytes()
        ),
        "worker package",
    )
    digests = dict(
        reversed(line.split())
        for line in (folder / "extra.check").read_text().splitlines()
    )
    require(
        digests
        == {
            "ask_begin.py": "476d94a57146e4ddf1c01cfa3581f296f9de4043d481b370fe7639159c5d937b"
            if short
            else "628139e3503c587dab0817f832360b69fdf1a911f2ae145b2e0ccb0d8184528f",
            "../probe/begin_trial.py": sha256(
                (HERE / "begin_trial.py").read_bytes()
            ).hexdigest(),
            "samples/fresh.json": sha256(
                (json.dumps(begin_cases.cases(), indent=2) + "\n").encode()
            ).hexdigest(),
        },
        "client files",
    )
    rows = list(edit_stats.read(folder, panel=panel))
    previous = 0
    for row in rows:
        delta = row["elapsed_s"] - previous - row["command_s"] - row["checks_s"]
        require(-1e-5 <= delta <= 0.5 and row["epoch"] == rows[0]["epoch"], row["case"])
        previous = row["elapsed_s"]
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        free, begun = sorted((a, b), key=lambda t: t["mode"] == "begun")
        require(
            free["case"] == begun["case"]
            and free["slot"] != begun["slot"]
            and free["turn"] != begun["turn"],
            free["case"],
        )
        rendered = tokens["fresh" if short else panel, free["size"], free["case"]]
        require(
            free["input"] == rendered["free"] and begun["input"] == rendered["begun"],
            free["case"],
        )
        yield {
            "panel": panel,
            "size": free["size"],
            "function": free["case"],
            "begun_first": int(begun["turn"] == 0),
            "same_reuse": int(free["reused"] == begun["reused"]),
            "same_reply": int(
                (free["reply"], free["finish"]) == (begun["reply"], begun["finish"])
            ),
            **{
                r["mode"] + "_" + key: r[key]
                for r in (free, begun)
                for key in (
                    "input",
                    "output",
                    "reused",
                    "first_text_ms",
                    "command_s",
                    "checks_s",
                    "accepted",
                    "correct",
                    "fallback",
                )
            },
        }


def estimates(rows):
    names = sorted({r["function"] for r in rows})
    clusters = []
    for name in names:
        group = [r for r in rows if r["function"] == name]
        require(
            len(group) == 3 and {r["size"] for r in group} == set(begin_trial.SIZES),
            name,
        )
        clusters.append(
            tuple(
                sum(r[m + "_" + k] for r in group)
                for m in begin_trial.MODES
                for k in ("correct", "command_s")
            )
        )

    def measure(sample):
        a, s, b, t = map(sum, zip(*sample, strict=True))
        return (100 * (b - a) / (3 * len(sample)), 100 * (1 - t / s))

    observed = measure(clusters)
    rng = random.Random(begin_trial.SEED)
    draws = [
        measure(rng.choices(clusters, k=len(clusters))) for _ in range(paired.DRAWS)
    ]
    for i, name in enumerate(("change_pp", "saved_pct")):
        ordered = sorted(item[i] for item in draws)
        yield {
            "metric": name,
            "estimate": round(observed[i], 3),
            "p025": round(ordered[math.ceil(paired.DRAWS * 0.025) - 1], 3),
            "p975": round(ordered[math.ceil(paired.DRAWS * 0.975) - 1], 3),
        }


def summary(panel, pairs):
    for size in (*begin_trial.SIZES, 0):
        rows = [
            r
            for r in pairs
            if r["function"] != "load" and (not size or r["size"] == size)
        ]
        item = {
            "panel": panel,
            "size": size or "all",
            "pairs": len(rows),
            "gain": sum(r["begun_correct"] > r["free_correct"] for r in rows),
            "loss": sum(r["begun_correct"] < r["free_correct"] for r in rows),
            "same_reuse": sum(r["same_reuse"] for r in rows),
            "same_reply": sum(r["same_reply"] for r in rows),
            "faster": sum(r["begun_command_s"] < r["free_command_s"] for r in rows),
        }
        for m in begin_trial.MODES:

            def column(k, m=m, rows=rows):
                return [r[m + "_" + k] for r in rows]

            exact = sum(column("correct"))
            seconds = sum(column("command_s"))
            fields = {
                "exact": exact,
                "wrong_emitted": sum(column("accepted")) - exact,
                "tokens": sum(column("output")),
                "switches": sum(bool(v) for v in column("fallback")),
                "first_ms": median(column("first_text_ms")),
                "seconds": round(seconds, 5),
                "seconds_per_exact": round(seconds / exact, 5) if exact else "",
            }
            item.update({m + "_" + k: v for k, v in fields.items()})
        yield item


def footprint(source, candidate):
    """Count line substitutions only when both functions occupy the same lines."""
    left, right = source.split("\n"), candidate.split("\n")
    if len(left) != len(right):
        return "other"
    count = sum(x != y for x, y in zip(left, right, strict=True))
    return {0: "unchanged", 1: "one"}.get(count, "other")


def line_pairs(root):
    # This is an after-the-fact diagnostic. No reference enters the filter.
    cases = {item["id"]: item for item in begin_cases.cases()}
    observed = list(edit_stats.read(root / dirname("fast"), panel="fast"))
    for row in observed:
        if row["case"] == "load":
            continue
        item = cases[row["case"]]
        state = "reject"
        if row["accepted"]:
            state = footprint(item["source"], target.unfence(row["reply"]))
        require(footprint(item["source"], item["expected"]) == "one", item["id"])
        require(not row["correct"] or state == "one", item["id"])
        yield {
            "function": item["id"],
            "size": row["size"],
            "mode": row["mode"],
            "correct": row["correct"],
            "difference": state,
            "passes_syntax": row["accepted"],
            "passes_one_line": int(state == "one"),
        }


def line_counts(pairs):
    for mode in ("free", "begun"):
        rows = [x for x in pairs if x["mode"] == mode]
        require(len(rows) == 72, mode)
        good = sum(x["correct"] for x in rows)
        yield {
            "mode": mode,
            "replies": len(rows),
            "syntax": sum(x["passes_syntax"] for x in rows),
            "unchanged": sum(x["difference"] == "unchanged" for x in rows),
            "other": sum(x["difference"] == "other" for x in rows),
            "one": sum(x["passes_one_line"] for x in rows),
            "correct": good,
            "one_wrong": sum(x["passes_one_line"] for x in rows) - good,
        }


def tables(root, out, csv_file):
    if (root / dirname("fast") / "client.jsonl").is_file():
        checks = list(line_pairs(root))
        csv_file(out / "line_review.csv", checks)
        csv_file(out / "line_summary.csv", list(line_counts(checks)))
    cases, totals, intervals = [], [], []
    for panel in ("pilot", "fresh", "name", "fast"):
        if (root / dirname(panel) / "client.jsonl").is_file():
            pairs = list(read(root, panel))
            cases.extend(pairs)
            totals.extend(summary(panel, pairs))
            edits = [r for r in pairs if r["function"] != "load"]
            intervals.extend({"panel": panel, **r} for r in estimates(edits))
    if cases:
        csv_file(out / "opening_pairs.csv", cases)
        csv_file(out / "opening_summary.csv", totals)
        csv_file(out / "opening_intervals.csv", intervals)
