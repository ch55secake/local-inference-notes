"""Inspect the Qwen tokenizer's split at the beginning of a Python argument list."""

import argparse
import hashlib
import json
from pathlib import Path

HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def audit(tokenizer, entry, tokenizer_hash):
    """Use the same trailing assistant header as the full prompt experiment."""

    def encode(text):
        return tokenizer.encode(HEADER + text, add_special_tokens=False).ids

    name = entry["source"].split("(", 1)[0].rstrip()
    base = encode("")
    short = encode(name)
    long = encode(name + "(")

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    if (
        short[: len(base)] != base
        or long[:-1] != short
        or decode(long) != HEADER + name + "("
    ):
        raise ValueError(entry["id"])
    out = {
        "case": entry["id"],
        "tokenizer_sha256": tokenizer_hash,
        "name_tokens": short[len(base) :],
        "paren": long[-1],
        "name": name,
    }
    for kind in ("source", "expected"):
        text = entry[kind]
        ref = encode(text)
        pos = len(short)
        if decode(ref) != HEADER + text:
            raise ValueError(entry["id"])
        out[kind] = {
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "matches_name": ref[:pos] == short,
            "matches_paren": ref[: pos + 1] == long,
            "id": ref[pos],
            "piece": decode([ref[pos]]),
            "after_id": ref[pos + 1],
            "after": decode([ref[pos + 1]]),
        }
    return out


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    raw = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    for path in args.cases:
        for case in json.loads(path.read_text()):
            print(json.dumps(audit(tokenizer, case, raw), separators=(",", ":")))


if __name__ == "__main__":
    main()
