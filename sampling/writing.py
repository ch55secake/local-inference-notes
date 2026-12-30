"""Read the two-stage sampling design and reconstruct the new input IDs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vocabulary"))
import analyse
import proof
import sampler_trial
import screen
import stage


def records():
    fresh = json.loads((HERE / "prompts.json").read_text())
    yield from sampler_trial.panel(list(stage.prompts()), fresh)


def encode(path):
    from tokenizers import Tokenizer

    screen.file_digest(
        path, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    tok = Tokenizer.from_file(str(path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    with (HERE / "rendered.jsonl").open("w") as f:
        for item in records():
            if item["group"] == "writing":
                msg = proof.format_message(item["prompt"])
                ids = tok.encode(msg, add_special_tokens=False).ids
                print(
                    json.dumps(
                        {
                            "case": item["case"],
                            "sha256": hashlib.sha256(msg.encode()).hexdigest(),
                            "ids": ids,
                        },
                        separators=(",", ":"),
                    ),
                    file=f,
                )


def load():
    items = list(records())
    historic = proof.inputs(list(stage.prompts()))
    fresh = proof.inputs(
        [r for r in items if r["group"] == "writing"], HERE / "rendered.jsonl"
    )
    ids = {
        r["case"]: historic[r["case"]] for r in items if r["case"] not in fresh
    } | fresh
    assert len(ids) == len(items) == 84 and len(fresh) == 24
    assert all(len(ids[r["case"]]) + r["cap"] + 9 <= 1536 for r in items)
    answers = analyse.answers()
    assert {
        r["case"] for r in items if r["group"] == "checks"
    } == ids.keys() & answers.keys()
    return items, ids, answers


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    if args.tokenizer:
        encode(args.tokenizer)
    items, _, _ = load()
    print(len(items), "prompts, including 24 new writing requests")
