"""Compare actual chat prompts with the next prompt on each conversation."""

import argparse
import hashlib
import json
from pathlib import Path

import growing_trial
import quiet
from probe import query_http
from turn_tokens import shared
from workload import read_config


def encode(server, turns):
    if quiet.k10temp() >= 84:
        raise RuntimeError("Host CPU too warm for the token audit")
    body = {
        "model": "bench",
        "messages": turns,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    value = json.loads(query_http(server, "/tokenize", body))
    ids = value["tokens"]
    if not ids or len(ids) != value["count"]:
        raise ValueError("Unexpected tokenizer response")
    return ids


def inspect(server, rows, schedule=growing_trial):
    logs = schedule.logs()
    turns = {key: [] for key in logs}
    prior = {}
    for i, (row, case) in enumerate(zip(rows, schedule.plan(), strict=True), 1):
        label = case[0]
        history = turns[label]
        text = ("" if history else logs[label][0]) + case[4]
        history.append({"role": "user", "content": text})
        current = encode(server, history)
        if (
            len(current) != row["input"]
            or row["size"] != label
            or row["prompt"] != case[4]
        ):
            raise ValueError(f"Wrong prompt at turn {i}")
        digest = hashlib.sha256(json.dumps(current).encode()).hexdigest()
        if label in prior:
            previous, ids, signature = prior[label]
            common = shared(ids, current)
            yield {
                "turn": i,
                "previous": previous,
                "log": label,
                "before": len(ids),
                "after": len(current),
                "common": common,
                "left_digest": signature,
                "right_digest": digest,
                "left_suffix": ids[common : common + 6],
                "right_suffix": current[common : common + 6],
            }
        prior[label] = i, current, digest
        history.append({"role": "assistant", "content": row["reply"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    cfg = read_config(args.name)[0]
    records = list(map(json.loads, args.trace.read_text().splitlines()))
    if args.trace.parent.name == "alignment":
        import alignment_trial as trial
    elif args.trace.parent.name == "returning":
        import return_trial as trial
    else:
        trial = growing_trial
    for record in inspect(cfg, records, trial):
        print(json.dumps(record, separators=(",", ":")), flush=True)
