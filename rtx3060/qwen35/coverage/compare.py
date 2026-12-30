"""Compare draft token lists on recorded Qwen3.5-4B replies, without generating text.

Run with Python 3.11+ and tokenizers==1.0.1 from the coverage directory.
Pass the downloaded tokenizer.json and draft_vocab_ids.json, in that order.
The two inputs in this analysis came from
https://huggingface.co/cyankiwi/Qwen3.5-4B-AWQ-4bit/resolve/d3e78b50c727b1f34802f440ca84b25781625352/tokenizer.json
https://github.com/syv-ai/HyperQwen/blob/main/qwen3.8/prepare/draft_vocab_ids.json
No new weights, generation or benchmark. Token ID coverage only. We interpret both
lists in Qwen3.5's tokenizer, keeping the same 288 special IDs available in each.
The compared lists contain 40960 entries. HyperQwen already includes 16 of those
special IDs. Rake normally adds them separately. Neither list constrains the target.
The recorded request totals may include end markers and noncanonical segmentations.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

BASE = Path(__file__).resolve().parents[1]


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input changed: {path.name}")
    return path


def traces(name):
    path = BASE / "stride/data" / name
    return [r for r in map(json.loads, path.read_text().splitlines()) if r["k"] == 4]


def groups():
    daily = traces("everyday.jsonl") + traces("hold.jsonl")
    yield "Everyday, mixed", daily
    yield (
        "Everyday, excluding code",
        [r for r in daily if not r["case"].startswith("code-")],
    )
    yield "Cheese essays", traces("essays.jsonl")
    fresh = traces("xfresh.jsonl")
    yield "Code generation", [r for r in fresh if r["case"].startswith("code-")]
    yield "Stories", [r for r in fresh if r["case"].startswith("story-")]
    yield "Python edits", traces("xpatches.jsonl") + traces("xconfirm.jsonl")
    yield (
        "Additional Python edits, instruction last",
        [r for r in traces("position.trace") if r["suite"] == "placement-last"],
    )


def main(token_file, other_file):
    tok = Tokenizer.from_file(
        str(
            checked(
                token_file,
                "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
            )
        )
    )
    if hasattr(tok, "compile"):
        tok = tok.compile()
    mine = checked(
        BASE / "warm/install/swift/rake_swift/freq.json",
        "a853ff0a47f15e2846ad32a2241df1db801e6c10be937b8fb9b026070e38261e",
    )
    other = checked(
        other_file, "b64b6dfcf5441eb995ddf77d3d37b018e91b88c56ad1b4c5774ad8fbfac1c388"
    )
    a = set(json.loads(mine.read_text())["ids"])
    b = set(json.loads(other.read_text()))
    assert len(a) == len(b) == 40960 and tok.id_to_token(248044) == "<|endoftext|>"
    assert min(a | b) >= 0 and max(a | b) < 248320
    special = set(range(248032, 248320))
    a |= special
    b |= special
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "workload",
            "replies",
            "temperature",
            "hit_cap",
            "reported_output_tokens",
            "retokenized_text",
            "rake_missing",
            "hyperqwen_missing",
            "rake_coverage_pct",
            "hyperqwen_coverage_pct",
            "more_covered_replies",
            "tied",
            "fewer_covered_replies",
        ]
    )
    for label, rows in groups():
        assert len(rows) == len({r["prompt"] for r in rows})
        assert len({r["temperature"] for r in rows}) == 1
        assert all(r["isolated"] and not r["quick"] and not r["cached"] for r in rows)
        batches = [tok.encode(r["reply"], add_special_tokens=False).ids for r in rows]
        n = sum(map(len, batches))
        missing_a = [sum(i not in a for i in ids) for ids in batches]
        missing_b = [sum(i not in b for i in ids) for ids in batches]
        deltas = [x - y for x, y in zip(missing_a, missing_b, strict=True)]
        writer.writerow(
            [
                label,
                len(rows),
                rows[0]["temperature"],
                sum(r["finish"] == "length" for r in rows),
                sum(r["generated"] for r in rows),
                n,
                sum(missing_a),
                sum(missing_b),
                round(100 * (1 - sum(missing_a) / n), 3),
                round(100 * (1 - sum(missing_b) / n), 3),
                sum(d > 0 for d in deltas),
                deltas.count(0),
                sum(d < 0 for d in deltas),
            ]
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
