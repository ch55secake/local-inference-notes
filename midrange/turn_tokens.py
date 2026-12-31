"""Re-tokenize follow-ups on the same server after timing the conversation."""

import argparse
import hashlib
import itertools
import json
import os
import re
from pathlib import Path

import quiet
import recall
import turn_trial as trial
from probe import query_http


def renders(rows):
    records = iter(rows)
    for size in trial.SIZES:
        seq = trial.steps(size, *recall.archive(size, trial.TRIAL))
        previous = None
        while True:
            try:
                case, messages, _, _, _, meta = seq.send(previous)
            except StopIteration:
                break
            row = next(records)
            if case != row["case"]:
                raise ValueError("Turn order changed")
            if meta["kind"] == "follow":
                text = (
                    "<|im_start|>user\n"
                    + messages[0]["content"].strip()
                    + "<|im_end|>\n<|im_start|>assistant\n"
                    + trial.EMPTY
                )
                yield row, previous, messages, text, previous["reply"]
            previous = row
    if next(records, None) is not None:
        raise ValueError("Trailing requests")


def shared(a, b):
    return sum(1 for _ in itertools.takewhile(lambda z: z[0] == z[1], zip(a, b)))


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def measure(cfg, rows):
    def encode(**body):
        value = json.loads(query_http(cfg, "/tokenize", {"model": "bench", **body}))
        ids = value["tokens"]
        if len(ids) != value["count"] or not ids:
            raise ValueError("Empty tokenization")
        return ids

    for row, prev, messages, text, reply in renders(rows):
        if quiet.building() or quiet.k10temp() >= 80:
            raise RuntimeError("Host became busy")
        prompt = encode(prompt=text, add_special_tokens=False)
        answer = encode(prompt=reply, add_special_tokens=False)
        follow = encode(
            messages=messages, chat_template_kwargs={"enable_thinking": False}
        )
        if (len(prompt), len(follow)) != (prev["input_tokens"], row["input_tokens"]):
            raise ValueError(
                (
                    row["case"],
                    len(prompt),
                    prev["input_tokens"],
                    len(follow),
                    row["input_tokens"],
                )
            )
        yield {
            "case": row["case"],
            "prompt_hash": digest(text),
            "reply_hash": digest(reply),
            "prompt": len(prompt),
            "reencoded": len(answer),
            "follow": len(follow),
            "common": shared(prompt + answer, follow),
            "reused": row["reused"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name)
        or os.environ.get("RAKE_WAIT_FOR_BUILD") != "1"
    ):
        parser.error("Specify a local name and enable build checks.")
    server = trial.read_config(args.name)
    rows = list(map(json.loads, args.trace.read_text().splitlines()))
    for record in measure(server[0], rows):
        print(json.dumps(record, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
