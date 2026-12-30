"""Read frozen text edits. Only the prompt and generation controls go to the GPU."""

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE.parent / "vocabulary"
sys.path.insert(0, str(V))
import analyse
import proof
import screen
import stage
from terminal import message

FRESH = HERE / "tasks.json"


def tasks():
    items = json.loads(FRESH.read_text())
    assert len(items) == len({t["file"] + "#" + t["name"] for t in items}) == 24
    assert Counter(t["kind"] for t in items) == {
        "literal": 6,
        "rename": 6,
        "insert": 6,
        "delete": 6,
    }
    known = {i["prompt"] for i in stage.prompts()}
    for n, t in enumerate(items, 1):
        source = t["source"]
        expect = t["expected"]
        assert hashlib.sha256(source.encode()).hexdigest() == t["sha256"]
        assert (
            ast.parse(source).body[0].name
            == ast.parse(expect).body[0].name
            == t["name"]
        )
        assert source != expect
        assert not any(source in q for q in known)
        row = {
            "case": f"unseen-{n:02d}-{t['name']}",
            "group": "unseen",
            "kind": t["kind"],
            "prompt": message(source, t["instruction"]),
            "temperature": 0.0,
            "cap": 768,
            "seed": 17,
        }
        yield row, expect


def encode(path):
    from tokenizers import Tokenizer

    screen.file_digest(
        path, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    tok = Tokenizer.from_file(str(path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    data = []
    for r, ref in tasks():
        rendered = proof.format_message(r["prompt"])
        ids = tok.encode(rendered, add_special_tokens=False).ids
        target = tok.encode(ref, add_special_tokens=False).ids
        assert len(target) + 1 < r["cap"]
        assert len(ids) + r["cap"] + 16 <= 1536, (r["case"], len(ids))
        data.append(
            {
                "case": r["case"],
                "sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                "ids": ids,
                "expected_tokens": len(target),
            }
        )
    with (HERE / "rendered.jsonl").open("w") as f:
        for row in data:
            print(json.dumps(row, separators=(",", ":")), file=f)
    print(
        "Prompt range",
        min(len(r["ids"]) for r in data),
        max(len(r["ids"]) for r in data),
    )


def load():
    items = [e for e in stage.prompts() if e["group"] in ("edits", "last", "new-edits")]
    historical = proof.inputs(list(stage.prompts()))
    prompts = {r["case"]: historical[r["case"]] for r in items}
    expected = analyse.answers()
    for (r, ref), tok in zip(
        tasks(), analyse.read(HERE / "rendered.jsonl"), strict=True
    ):
        assert tok["case"] == r["case"]
        assert (
            tok["sha256"]
            == hashlib.sha256(proof.format_message(r["prompt"]).encode()).hexdigest()
        )
        assert (
            len(tok["ids"]) + r["cap"] + 16 <= 1536
            and tok["expected_tokens"] + 1 < r["cap"]
        )
        prompts[r["case"]] = tok["ids"]
        items.append(r)
        expected[r["case"]] = ref
    assert len(prompts) == len({r["prompt"] for r in items}) == 96
    common = ("case", "group", "prompt", "temperature", "cap", "seed")
    records = [{k: r[k] for k in common} for r in items]
    assert all(
        r["temperature"] == 0 and len(prompts[r["case"]]) + r["cap"] + 16 <= 1536
        for r in records
    )
    return records, prompts, expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    if args.tokenizer:
        encode(args.tokenizer)
    records, _, _ = load()
    print(Counter(r["group"] for r in records))
