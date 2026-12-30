"""Create a self-contained reader for the recorded replies. Requires no server."""

import json
import sys
from pathlib import Path

from messages import cases

root = Path(__file__).resolve().parent
questions = [{"id": case, "turns": messages} for case, messages in cases()]
models = []
tags = sys.argv[1:] or json.loads((root / "viewer.json").read_text())
for tag in tags:
    if tag == "q3tuned":
        name, method = "Qwen3 4B", "Instruct 2507 · EAGLE-3"
    elif tag == "q3plain":
        name, method = "Qwen3 4B", "Instruct 2507 · plain"
    else:
        assert tag.isalnum()
        launch = (root / "results" / (tag + ".cli")).read_text().split()
        size, mode = launch[-3:-1]
        name = "Qwen3.5 " + size.upper()
        method = "Thinking off · " + ("plain" if mode == "plain" else "MTP-" + mode[-1])
        if mode.startswith("shared"):
            method += " · shared loader"
    replies = []
    for record in (root / "results" / (tag + ".jsonl")).read_text().splitlines():
        row = json.loads(record)
        assert row["case"] == questions[len(replies)]["id"]
        replies.append(
            {
                k: row[k]
                for k in (
                    "reply",
                    "words",
                    "visible_ms",
                    "e2e_ms",
                    "decode_tps",
                    "prefill_ms",
                    "finish",
                )
            }
        )
    assert len(replies) == 24
    item = {"name": name, "method": method, "replies": replies}
    match = next((m for m in models if m["name"] == name), None)
    if match is None:
        models.append(item)
    else:
        match.setdefault("alternatives", []).append(item)
assert len(models) in (2, 3)
payload = json.dumps(
    {"questions": questions, "models": models}, ensure_ascii=False
).replace("<", r"\u003c")
source = (root / "reader.template").read_text()
assert source.count("DATA_GOES_HERE") == 1
(root / "compare.html").write_text(source.replace("DATA_GOES_HERE", payload))
