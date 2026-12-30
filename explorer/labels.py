"""Extract only the observed token labels needed to read paired code traces."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vocabulary"))
import analyse
import screen

GROUPS = ("new-edits", "new-code")
FILE = HERE / "pieces.json"


def texts(folder):
    for r in analyse.read(folder / "result.jsonl"):
        if r["group"] in GROUPS:
            yield r["ids"], r["reply"]


def encode(folder, path):
    from tokenizers import Tokenizer

    screen.file_digest(
        path, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    tok = Tokenizer.from_file(str(path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    pieces = {
        str(i): tok.decode([i])
        for i in sorted({i for ids, _ in texts(folder) for i in ids})
    }
    FILE.write_text(json.dumps(pieces, ensure_ascii=True, indent=1) + "\n")


def decode(folder):
    mapping = {int(k): v for k, v in json.loads(FILE.read_text()).items()}
    seen = set()
    for ids, msg in texts(folder):
        assert "".join(mapping[i] for i in ids) == msg
        seen.update(ids)
    assert seen == set(mapping)
    return mapping


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--folder", type=Path, default=analyse.DATA / "lists")
    args = p.parse_args()
    if args.tokenizer:
        encode(args.folder, args.tokenizer)
    print(len(decode(args.folder)), "observed labels checked")
