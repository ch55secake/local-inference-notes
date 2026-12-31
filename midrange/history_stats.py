"""Rebuild continuous chat pairs from the terminal replies and timing lines."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import history_trial as trial
from report import require

HERE = Path(__file__).resolve().parent


def read(folder):
    receipts = (folder / "history.check").read_text().strip().splitlines()
    require(
        receipts
        == [
            trial.SHA + "  ask_history.py",
            sha256((HERE / "history_trial.py").read_bytes()).hexdigest()
            + "  ../probe/history_trial.py",
        ],
        "chat client manifest",
    )
    rows = iter(map(json.loads, (folder / "history.jsonl").read_text().splitlines()))
    end = 0
    for file, order, mode in trial.plan():
        doc, tasks = trial.prompts(file)
        history = []
        for i, (kind, prompt, expected) in enumerate(tasks):
            r = next(rows)
            if i == 1:
                history = []
            require(
                (r["trial"], r["order"], r["mode"], r["index"], r["kind"])
                == (file, order, mode, i, kind),
                file,
            )
            require(
                r["history"] == trial.digest(json.dumps(history, ensure_ascii=False))
                and r["context"] == trial.digest(doc)
                and (r["prompt"], r["expected"]) == (prompt, expected)
                and r["reply"].strip()
                and trial.SIZE - 2048 < r["input"] <= trial.SIZE + 9000
                and 0 <= r["reused"] < r["input"]
                and r["reused"] % 64 == 0
                and r["finish"] in ("stop", "length")
                and 0 < r["output"] <= 1024
                and 0
                < r["first_token_ms"]
                <= r["first_text_ms"]
                <= r["client_s"] * 1000 + 1
                and r["client_s"] <= r["wall_s"] + 0.001
                and 0 <= r["checks_s"] < 600
                and r["epoch"] >= end - 0.01,
                (file, mode, i),
            )
            end = r["epoch"] + r["wall_s"]
            correct = (
                None
                if expected is None
                else int(r["reply"].strip() == expected and r["finish"] == "stop")
            )
            yield {**r, "correct": correct}
            history.extend([prompt, r["reply"]])
    require(next(rows, None) is None, "extra chat turn")


def compare(rows):
    for file in trial.FILES:
        normal, retain = (
            [r for r in rows if r["trial"] == file and r["mode"] == m]
            for m in ("normal", "retain")
        )
        for a, b in zip(normal, retain, strict=True):
            require(a["index"] == b["index"] and a["prompt"] == b["prompt"], file)
            yield {
                "file": file,
                "turn": a["index"],
                "kind": a["kind"],
                "retain_first": b["order"] == 0,
                "same_history": int(a["history"] == b["history"]),
                "same_reply": int(
                    (a["reply"], a["finish"]) == (b["reply"], b["finish"])
                ),
                "first_saved_ms": a["first_text_ms"] - b["first_text_ms"],
                **{
                    r["mode"] + "_" + k: r[k]
                    for r in (a, b)
                    for k in (
                        "input",
                        "reused",
                        "output",
                        "finish",
                        "correct",
                        "first_text_ms",
                        "client_s",
                        "wall_s",
                        "checks_s",
                    )
                },
            }


def summary(pairs):
    for part in ("open", "write", "ticket", "conversation"):
        chunk = [
            r
            for r in pairs
            if r["kind"] == part or (part == "conversation" and r["kind"] != "open")
        ]
        results = {
            "kind": part,
            "pairs": len(chunk),
            "same_history": sum(x["same_history"] for x in chunk),
            "same_reply": sum(x["same_reply"] for x in chunk),
            "earlier": sum(x["first_saved_ms"] > 0 for x in chunk),
            "median_saved_ms": median(x["first_saved_ms"] for x in chunk),
        }
        for mode in ("normal", "retain"):
            for field in ("wall_s", "client_s", "checks_s", "output"):
                key = mode + "_" + field
                results[key] = round(sum(r[key] for r in chunk), 6)
            results[mode + "_first_ms"] = median(
                x[mode + "_first_text_ms"] for x in chunk
            )
            results[mode + "_no_reuse"] = sum(x[mode + "_reused"] == 0 for x in chunk)
            results[mode + "_correct"] = sum(x[mode + "_correct"] == 1 for x in chunk)
            results[mode + "_graded"] = sum(
                x[mode + "_correct"] is not None for x in chunk
            )
        yield results


def tables(data, out, csv_file):
    if (data / "dialogue/history.jsonl").is_file():
        samples = list(compare(list(read(data / "dialogue"))))
        csv_file(out / "terminal_history.csv", samples)
        csv_file(out / "terminal_history_summary.csv", summary(samples))
