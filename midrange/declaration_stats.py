"""Audit and score identical questions about source with three static layouts."""

import json
from pathlib import Path
from statistics import median

import arrange_stats
import body_trial
import index_trial as trial
import locate_trial
import pack_context
import pack_trial
import source_trials
from report import require


def commands(folder):
    yield from arrange_stats.commands(folder, plan=trial.plan, count=225)


def body_commands(folder):
    yield from arrange_stats.commands(folder, plan=body_trial.plan, count=146)


def pairs(rows, *, body=False):
    positions = ("none", "end") if body else trial.POSITIONS
    yield from _matches(rows, positions, "turn", 70 if body else 72)


def locate_commands(folder):
    yield from arrange_stats.commands(folder, plan=locate_trial.plan, count=213)


def locate_pairs(rows):
    yield from _matches(rows, locate_trial.MODES, "task", 70)


def _matches(rows, positions, number, count):
    grouped = {}
    for row in rows:
        if not row["turn"]:
            continue
        arms = grouped.setdefault((row["size"], row[number]), {})
        require(row["position"] not in arms, row["case"])
        arms[row["position"]] = row
    require(len(grouped) == count, f"Expected {count} questions")
    subjects = set()
    for key, arms in grouped.items():
        require(set(arms) == set(positions), key)
        base = arms[positions[0]]
        core = {
            k: base[k]
            for k in ("size", number, "subset", "path", "subject", "expected")
        }
        require(all(r[k] == v for k, v in core.items() for r in arms.values()), key)
        subjects.add((core["path"], core["subject"]))
        yield {
            **core,
            **{
                label + "_" + field: arms[label][field]
                for label in positions
                for field in (
                    "input",
                    "reused",
                    "first_text_ms",
                    "command_s",
                    "reply",
                    "finish",
                    "exact",
                )
            },
        }
    require(len(subjects) == count, "Duplicate definitions")


def summary(rows, paired, *, body=False):
    positions = ("none", "end") if body else trial.POSITIONS
    for n in (*trial.mixed.SIZES, 0):
        for subset in ("previous", "new", "all"):
            group = [
                r
                for r in paired
                if (not n or n == r["size"])
                and (subset == "all" or r["subset"] == subset)
            ]
            for label in positions:
                openings = [
                    r
                    for r in rows
                    if not r["turn"]
                    and r["position"] == label
                    and (not n or n == r["size"])
                ]
                require(len(openings) == (1 if n else 3), label)

                def series(field, label=label, group=group):
                    return [r[label + "_" + field] for r in group]

                yield {
                    "size": n or "all",
                    "subset": subset,
                    "position": label,
                    "questions": len(group),
                    "correct": sum(series("exact")),
                    "gained": sum(r[label + "_exact"] > r["none_exact"] for r in group),
                    "lost": sum(r[label + "_exact"] < r["none_exact"] for r in group),
                    "same_reply": sum(
                        (r[label + "_reply"], r[label + "_finish"])
                        == (r["none_reply"], r["none_finish"])
                        for r in group
                    ),
                    "median_added": median(
                        r[label + "_input"] - r["none_input"] for r in group
                    ),
                    "limit_reached": series("finish").count("length"),
                    "misses": series("reused").count(0),
                    "median_reused": median(series("reused")),
                    "median_first_ms": median(series("first_text_ms")),
                    "command_s": round(sum(series("command_s")), 4),
                    "opening_s": round(sum(r["command_s"] for r in openings), 4)
                    if subset == "all"
                    else "",
                    "elapsed_commands_s": round(
                        sum(series("command_s"))
                        + sum(r["command_s"] for r in openings),
                        4,
                    )
                    if subset == "all"
                    else "",
                }


def locate_summary(rows, paired):
    for n in (*trial.mixed.SIZES, 0):
        group = [r for r in paired if not n or n == r["size"]]
        openings = [r for r in rows if not r["turn"] and (not n or n == r["size"])]
        require(len(openings) == (1 if n else 3), n)
        for label in locate_trial.MODES:
            data = [
                r for r in rows if r["position"] == label and (not n or n == r["size"])
            ]
            require(len(data) == len(group), label)
            yield {
                "size": n or "all",
                "mode": label,
                "questions": len(group),
                "correct": sum(r["exact"] for r in data),
                "gained": sum(r[label + "_exact"] > r["original_exact"] for r in group),
                "lost": sum(r[label + "_exact"] < r["original_exact"] for r in group),
                "limit_reached": sum(r["finish"] == "length" for r in data),
                "generated": sum(r["output"] for r in data),
                "median_added": median(
                    r[label + "_input"] - r["original_input"] for r in group
                ),
                "median_reused": median(r["reused"] for r in data),
                "misses": sum(not r["reused"] for r in data),
                "median_first_ms": median(r["first_text_ms"] for r in data),
                "command_s": round(sum(r["command_s"] for r in data), 4),
                "shared_open_s": round(sum(r["command_s"] for r in openings), 4),
            }


def pack_times(path):
    files = source_trials.collect()
    raw = path.read_text().splitlines()
    tool = pack_trial.sha(Path(pack_context.__file__).read_bytes())
    previous = 0
    grouped = {}
    for line, (n, step, mode, active, index, _) in zip(
        raw, pack_trial.plan(), strict=True
    ):
        item = json.loads(line)
        if (n, mode) not in grouped:
            text = pack_context.render(
                source_trials.FILES[str(n)], active, files.__getitem__, index=index
            )
            grouped[n, mode] = (text.encode(), [])
        content, times = grouped[n, mode]
        require(
            (item["size"], item["round"], item["mode"]) == (n, step, mode)
            and item["bytes"] == len(content)
            and item["sha256"] == pack_trial.sha(content)
            and item["tool_sha256"] == tool
            and item["start"] >= previous
            and 0 < item["elapsed"] < 10,
            (n, step, mode),
        )
        previous = item["start"] + item["elapsed"]
        times.append(1000 * item["elapsed"])
    for n in source_trials.SIZES:
        for mode in pack_trial.METHODS:
            data, ms = grouped[n, mode]
            require(len(ms) == len(pack_trial.METHODS), (n, mode))
            yield {
                "size": n,
                "method": mode,
                "runs": len(ms),
                "bytes": len(data),
                "min_ms": round(min(ms), 2),
                "median_ms": round(median(ms), 2),
                "max_ms": round(max(ms), 2),
            }
