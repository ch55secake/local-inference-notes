"""Render a portable comparison of two recorded single-user streams."""

import csv
import json
from pathlib import Path

from holdout import CASES
from messages import cases
from outside import EXAMPLES

ROOT = Path(__file__).resolve().parent


def fields(row):
    keys = (
        "input_tokens",
        "generated",
        "visible_ms",
        "e2e_ms",
        "prefill_ms",
        "finish",
        "decode_tps",
        "chunks",
        "reply",
    )
    return {k: row.get(k) for k in keys}


def display(row):
    mode = row["mode"]
    run = row["run"]
    labels = {
        "qzref": "Previous tuning",
        "qzret": "Previous tuning, repeat",
        "qzshort": "Lean, 3 drafts",
        "qzfour": "Fast, 4 drafts",
        "qzbest": "Fast, repeat",
        "qzprob": "Full vocabulary, 3 drafts",
        "qzfull2": "Full vocabulary, 2 drafts",
        "qzblock": "Block verification",
        "qzhead8": "8-bit output",
        "qzhead4": "4-bit output",
    }
    if run in labels:
        return labels[run]
    if mode == "plain":
        return "Plain 9B"
    if mode.startswith("shared"):
        return "Original · " + mode[-1] + " draft" + ("s" if mode[-1] != "1" else "")
    desc = [
        str(mode[1]) + " drafts",
        (
            "full"
            if mode.endswith("s0")
            else f"{int(mode.split('s')[-1]) * 1024:,} rows"
        ),
    ]
    if row["draft_head_bits"] != "16":
        desc.append(row["draft_head_bits"] + "-bit draft")
    if row["main_head_bits"] != "16":
        desc.append(row["main_head_bits"] + "-bit output")
    if row["verifier"] == "block":
        desc.append("block")
    if int(row["rescored_candidates"]):
        desc.append("rescore")
    return " · ".join(desc)


def main():
    messages = [
        {"name": name, "text": "\n\n".join(t["content"] for t in turns)}
        for name, turns in cases()
    ]
    prompts = {
        "messages": messages,
        "greedy": messages[:6],
        "outside": [
            {"name": f"Copy {i}", "text": x} for i, x in enumerate(EXAMPLES, 1)
        ],
        "holdout": [{"name": f"New {i}", "text": x} for i, x in enumerate(CASES, 1)],
    }
    runs = {}
    with (ROOT / "lengths.csv").open() as f:
        long_prefill = {
            r["run"]: r["median_prefill_ms"]
            for r in csv.DictReader(f)
            if r["workload"] == "4000"
        }
    with (ROOT / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            tag = row["run"]
            row["long_prefill_ms"] = long_prefill.get(tag)
            entry = {"name": display(row), "summary": row}
            for group, items in prompts.items():
                suffix = ".jsonl" if group == "messages" else "." + group
                file = ROOT / "results" / (tag + suffix)
                if file.is_file():
                    values = list(map(json.loads, file.read_text().splitlines()))
                    assert len(values) == len(items)
                    entry[group] = [fields(x) for x in values]
            runs[tag] = entry
    raw = json.dumps(
        {"prompts": prompts, "runs": runs}, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = (ROOT / "streams.template").read_text()
    assert template.count("__DATA__") == 1
    (ROOT / "compare.html").write_text(template.replace("__DATA__", raw))


if __name__ == "__main__":
    main()
