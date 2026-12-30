"""Join launch and first-text clocks to the actual output of four clients."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import median

CLIENT = Path(__file__).resolve().parents[1] / "client"
ORDER = ("python", "go", "python-open", "go-open")
NAMES = ("Python · new", "Go · new", "Python · open", "Go · open")


def records():
    with (CLIENT / "open_cases.csv").open() as source:
        prompts = list(csv.DictReader(source))
    group = [{} for _ in prompts]
    with (CLIENT / "open/result.jsonl").open() as source:
        for row in map(json.loads, source):
            idx, name = row["case"], row["client"]
            assert name in ORDER and name not in group[idx]
            assert (
                hashlib.sha256(prompts[idx]["prompt"].encode()).hexdigest()
                == row["prompt_sha256"]
            )
            group[idx][name] = row
    assert len(group) == 28
    return prompts, group


def clocks():
    prompts, group = records()
    examples = []
    for msg, by_name in zip(prompts, group, strict=True):
        text = msg["prompt"]
        outcomes = {(r["reply"], r["tokens"], r["finish"]) for r in by_name.values()}
        assert len(outcomes) == 1 and set(by_name) == set(ORDER)
        answer, count, finish = outcomes.pop()
        assert finish == "stop"
        steps = []
        for name in ORDER:
            r = by_name[name]
            assert r["tokens"] == int(msg[name + "_tokens"])
            assert r["visible_ms"] == float(msg[name + "_visible_ms"])
            assert r["wall_ms"] == float(msg[name + "_wall_ms"])
            steps.append(
                {
                    "first": r["visible_ms"],
                    "internal": r["reported_visible_ms"],
                    "ms": r["wall_ms"],
                    "prefill": 1000 * r["counts"]["request_prefill_time_seconds_sum"],
                    "stop": True,
                    "exact": None,
                    "count": count,
                }
            )
        examples.append(
            {
                "title": text[:72].rstrip() + ("…" if len(text) > 72 else ""),
                "prompt": text,
                "alt": "",
                "same": True,
                "expected": None,
                "a": dict(steps[0], text=answer),
                "b": steps[2],
                "clocks": steps,
            }
        )
    return {
        "id": "command",
        "name": "First text · four clients",
        "title": "How long did the user wait?",
        "labels": NAMES,
        "desc": "Each client sent the same 28 messages to a warm server, one at a time. All four returned identical text. The medians below start at command launch or submission to a client that is already open. Client timers start later.",
        "source": "client/README.md",
        "cases": examples,
        "medians": [
            {
                key: median(c["clocks"][j][key] for c in examples)
                for key in ("first", "ms", "prefill")
            }
            for j in range(len(ORDER))
        ],
    }
