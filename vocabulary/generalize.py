"""Evaluate the fixed rankings on the 60 new responses of the original server."""

import argparse
import json
from pathlib import Path

import screen

HERE = Path(__file__).resolve().parent
INPUT = HERE / "fresh_tokens.jsonl"


def pairs():
    tasks = json.loads((HERE / "fresh.json").read_text())
    installed = HERE / "data/installed/result.jsonl"
    replies = [
        r
        for r in map(json.loads, installed.read_text().splitlines())
        if r["group"] != "prime" and r["k"] == 4
    ]
    assert len(replies) == 60
    for item, r in zip(tasks, replies, strict=True):
        assert item["case"] == r["case"] and item["group"] == r["group"]
        yield {
            "prompt": item["prompt"],
            "reply": r["reply"],
            "group": r["group"],
            "tag": item["case"],
        }


def encode(path):
    from tokenizers import Tokenizer

    screen.file_digest(
        path, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    tok = Tokenizer.from_file(str(path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    with INPUT.open("w") as f:
        for texts in pairs():
            record = {
                "digest": screen.fingerprint(texts),
                "tag": texts["tag"],
                "group": texts["group"],
            }
            record.update(
                {
                    k: tok.encode(texts[k], add_special_tokens=False).ids
                    for k in ("prompt", "reply")
                }
            )
            print(json.dumps(record, separators=(",", ":")), file=f)


def fresh():
    old = screen.records()
    known = {tuple(r["prompt"]) for r in old}
    data = [r for r in old if r["group"] == "fit"]
    for record, item in zip(
        map(json.loads, INPUT.read_text().splitlines()), pairs(), strict=True
    ):
        assert record["tag"] == item["tag"] and record["group"] == item["group"]
        assert record["digest"] == screen.fingerprint(item)
        assert tuple(record["prompt"]) not in known
        known.add(tuple(record["prompt"]))
        data.append(record)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--retokenize", type=Path)
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    if args.retokenize:
        encode(args.retokenize)
    screen.screen(fresh(), args.out, "holdout.csv")
