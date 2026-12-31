"""Score exact functions separately from parsed trees and the client filter."""

import ast
import json
from hashlib import sha256
from pathlib import Path

import begin_cases
import begin_stats
import edit_cases
import edit_stats
import frame_trial
import target
from report import require

HERE = Path(__file__).resolve().parent


def score(row, expected):
    text = target.unfence(row["reply"])
    exact = tree = False
    if row["finish"] == "stop":
        exact = text == expected
        try:
            tree = ast.dump(ast.parse(text)) == ast.dump(ast.parse(expected))
        except (ValueError, SyntaxError, RecursionError):
            pass
    require(not exact or tree, row["case"])
    return int(exact), int(tree)


def read(data):
    root = data / "begin-pilot"
    captured = root / "frames.jsonl"
    if not captured.is_file():
        return
    hashes = dict(
        reversed(line.split())
        for line in (root / "frames.check").read_text().splitlines()
    )
    require(
        hashes.get("../probe/frame_trial.py")
        == sha256((HERE / "frame_trial.py").read_bytes()).hexdigest(),
        "pilot variant driver",
    )
    require(
        hashes.get("ask_frame.py")
        == "e2867c35347d0334036a0b9c3453bac75f9cc24643ae256a3b1a1c81dee344a9",
        "pilot variants command",
    )
    base = {
        (r["case"], r["mode"]): r
        for r in edit_stats.read(root, panel="pilot")
        if r["size"] == 65536
    }
    rows = list(map(json.loads, captured.read_text().splitlines()))
    plan = list(frame_trial.plan(list(edit_cases.cases())))
    require(len(plan) == len(rows) == 72, "pilot variants")
    routes = (root / "frame-routes.check").read_text().splitlines()
    steps = (root / "frame-fallback.check").read_text().splitlines()
    for row, (task, mode, turn, slot), route, count in zip(
        rows, plan, routes, steps, strict=True
    ):
        width, proposed = map(int, route.split())
        lookup, neural = map(int, count.split())
        require(
            width == 7
            and proposed == lookup
            and lookup > 0
            and neural >= 0
            and (not neural or lookup >= 12),
            task["id"],
        )
        ctrl = base[task["id"], "free"]
        word = task["source"].split("(", 1)[0]
        mark = chr(96) * 3 + "python"
        prefix = {
            "free": "",
            "begun": word + "(",
            "plain": word,
            "marked": mark + "\n" + word + "(",
            "marked-name": mark + "\n" + word,
            "language": mark,
        }[mode]
        require(
            row["mode"] == mode
            and row["slot"] == slot
            and row["turn"] == turn
            and all(
                row[k] == ctrl[k]
                for k in ("case", "project_sha256", "source_sha256", "instruction")
            )
            and row["reply"].startswith(prefix)
            and 0 <= row["input"] - ctrl["input"] <= 12
            and 0 <= row["reused"] < row["input"]
            and 0 < row["output"] <= 768
            and row["finish"] in ("stop", "length")
            and 0
            < row["first_token_ms"]
            <= row["first_text_ms"]
            <= row["client_s"] * 1000 + 1
            and row["client_s"] <= row["command_s"] + 0.001,
            (task["id"], mode),
        )
        try:
            target.function_only(task["source"], row["reply"], row["finish"])
            accepted = 1
        except ValueError:
            accepted = 0
        yield {**row, "accepted": accepted, "size": 65536}


def totals(panel, rows, modes, specs):
    for mode in modes:
        subset = [row for row in rows if row["mode"] == mode and row["case"] != "load"]
        exact, tree = map(
            sum, zip(*(score(row, specs[row["case"]]) for row in subset), strict=True)
        )
        yield {
            "panel": panel,
            "mode": mode,
            "commands": len(subset),
            "exact": exact,
            "parsed_matches": tree,
            "wrong_emitted": sum(r["accepted"] for r in subset) - exact,
            "command_s": round(sum(r["command_s"] for r in subset), 5),
            "generated": sum(r["output"] for r in subset),
            "full_reads": sum(r["reused"] == 0 for r in subset),
            "with_fence": sum(r["reply"].startswith(chr(96) * 3) for r in subset),
        }


def summary(data):
    pilot = {t["id"]: t["expected"] for t in edit_cases.cases()}
    for panel in ("pilot", "fresh", "name", "fast"):
        root = data / begin_stats.dirname(panel)
        if not (root / "client.jsonl").is_file():
            continue
        rows = list(edit_stats.read(root, panel=panel))
        specs = (
            pilot
            if panel == "pilot"
            else {t["id"]: t["expected"] for t in begin_cases.cases()}
        )
        yield from totals(panel, rows, ("free", "begun"), specs)
    variants = list(read(data))
    if variants:
        yield from totals("pilot-65K", variants, frame_trial.MODES, pilot)
