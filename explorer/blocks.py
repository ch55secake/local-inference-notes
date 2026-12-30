"""Rebuild copy proposals from visible token IDs and label verified blocks."""

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "lookup"))
import deck
import policy
from deck import analyse, proof, screen

EOS = 248046
WORDS = HERE / "copy_pieces.json"


def strings():
    records, inputs, _ = deck.load()
    for item in records:
        if item["group"] == "unseen":
            yield inputs[item["case"]], proof.format_message(item["prompt"])
    if (ROOT / "lookup/wide/result.jsonl").exists():
        import transfer

        records, inputs, _ = transfer.load()
        for item in records:
            assert item["group"] == "transfer"
            yield inputs[item["case"]], proof.format_message(item["prompt"])
    for name in ("data", "original", "wide"):
        f = ROOT / "lookup" / name / "result.jsonl"
        if f.exists():
            for row in analyse.read(f):
                if row["group"] not in ("unseen", "transfer"):
                    continue
                suffix = "<|im_end|>" if row["ids"][-1] == EOS else ""
                yield row["ids"], row["reply"] + suffix


def split_bytes(path, labels):
    """Invert the tokenizer's ByteLevel alphabet for partial UTF-8 units."""
    direct = {*range(33, 127), *range(161, 173), *range(174, 256)}
    inverse = {chr(n): n for n in direct}
    rest = [n for n in range(256) if n not in direct]
    inverse.update({chr(256 + i): n for i, n in enumerate(rest)})
    missing = {t for t, value in labels.items() if "\ufffd" in value}
    for encoded, idx in json.loads(path.read_text())["model"]["vocab"].items():
        if idx in missing:
            labels[idx] = [inverse[c] for c in encoded]
    assert all(type(labels[t]) is list for t in missing)


def decode(values):
    return b"".join(
        t.encode() if isinstance(t, str) else bytes(t) for t in values
    ).decode()


def lexicon(path=None):
    data = list(strings())
    seen = sorted({t for ids, _ in data for t in ids})
    if path is not None:
        from tokenizers import Tokenizer

        screen.file_digest(
            path, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
        )
        tok = Tokenizer.from_file(str(path))
        if hasattr(tok, "compile"):
            tok = tok.compile()
        labels = {t: tok.decode([t], skip_special_tokens=False) for t in seen}
        split_bytes(path, labels)
    else:
        labels = {int(k): v for k, v in json.loads(WORDS.read_text()).items()}
    assert list(labels) == seen
    for ids, text in data:
        assert decode(labels[t] for t in ids) == text
        if path is not None:
            assert tok.decode(ids, skip_special_tokens=False) == text
    if path is not None:
        WORDS.write_text(json.dumps(labels, indent=1, ensure_ascii=True) + "\n")
    return labels


def corrections(r, prompt, labels):
    """Independently replay the first non-matching token in each copy round."""
    ends = [n for _, n in r["chunks"]]
    assert ends[0] == 1 and ends[-1] == len(r["ids"])
    copier = policy.Copier(prompt)
    copier.append(r["ids"][:1])
    corrected = {}
    for start, end in pairwise(ends):
        proposal = copier.propose(r["k"], r["arm"])
        returned = r["ids"][start:end]
        assert proposal[: len(returned) - 1] == returned[:-1]
        if len(returned) <= len(proposal):
            t = proposal[len(returned) - 1]
            if t != returned[-1]:
                corrected[end] = labels[t]
            else:
                assert end == len(r["ids"])
        else:
            assert len(returned) == r["k"] + 1
        copier.append(returned)
    return corrected


def decorate(row, ids, labels):
    row["pieces"] = ["" if t == EOS else labels[t] for t in row["ids"]]
    assert decode(row["pieces"]) == row["reply"]
    row["absent"] = []
    if row["arm"] in ("native", "weighted"):
        row["corrected"] = corrections(row, ids, labels)
    elif row["arm"] == "single":
        assert row["k"] == 0
    else:
        allowed, _ = proof.support(row["arm"], ids, 40960)
        proof.audit(row, allowed)
        row["absent"] = [
            i
            for i, t in enumerate(row["ids"], 1)
            if t < proof.bank.TAIL and t not in allowed
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    print(len(lexicon(p.parse_args().tokenizer)), "observed copy labels checked")
