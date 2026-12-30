"""Offline shortlist comparison on disjoint prompt sets. No inference is run."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from bank import additions, split

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "rtx3060/qwen35"
ENGLISH = ARCHIVE / "warm/install/swift/rake_swift/freq.json"
OTHER = HERE / "vendor/draft_vocab_ids.json"
RECORDS = HERE / "inputs.jsonl"
TAIL = 248032
TOTAL = 248320
WIDTH = 40960
SIZES = (512, 1024, 2048, 4096, 8192, 12288, 16384, 20480, 24576, 32768, 40960)
SLOTS = 256


def file_digest(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input checksum mismatch for {path.name}")


def templates():
    file_digest(
        ENGLISH, "a853ff0a47f15e2846ad32a2241df1db801e6c10be937b8fb9b026070e38261e"
    )
    file_digest(
        OTHER, "b64b6dfcf5441eb995ddf77d3d37b018e91b88c56ad1b4c5774ad8fbfac1c388"
    )
    english = json.loads(ENGLISH.read_text())["ids"]
    original = json.loads(OTHER.read_text())
    other = [t for t in original if t < TAIL]
    missing = set(english) - set(other)
    output = other + [t for t in english if t in missing][: WIDTH - len(other)]
    assert len(set(english)) == len(set(original)) == len(set(output)) == WIDTH
    assert len(output) - len(other) == 16 and max(english + output) < TAIL
    return english, output


def selected():
    def read(fn):
        path = ARCHIVE / "stride/data" / (fn if "." in fn else fn + ".jsonl")
        for row in map(json.loads, path.read_text().splitlines()):
            if row.get("k") == 4:
                assert row["isolated"] and not row["cached"] and not row["quick"]
                yield row

    for name in ("contrast", "fiction", "editg"):
        for row in read(name):
            yield "fit", name, row
    for name in (
        "everyday",
        "hold",
        "essays",
        "xfresh",
        "xpatches",
        "xconfirm",
        "position.trace",
    ):
        for row in read(name):
            if name == "position.trace" and row["suite"] != "placement-last":
                continue
            if name in ("everyday", "hold"):
                group = (
                    "mixed-code" if row["case"].startswith("code-") else "mixed-prose"
                )
            elif name == "xfresh":
                group = "functions" if row["case"].startswith("code-") else "stories"
            elif name == "essays":
                group = "essays"
            elif name == "position.trace":
                group = "edits-last"
            else:
                group = "edits-first"
            yield group, name, row


def fingerprint(row):
    return hashlib.sha256((row["prompt"] + "\0" + row["reply"]).encode()).hexdigest()


def encode(file):
    from tokenizers import Tokenizer

    file_digest(
        file, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    tok = Tokenizer.from_file(str(file))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    assert tok.id_to_token(248044) == "<|endoftext|>"
    with RECORDS.open("w") as f:
        for group, name, row in selected():
            ids = [
                tok.encode(row[k], add_special_tokens=False).ids
                for k in ("prompt", "reply")
            ]
            item = {
                "group": group,
                "source": name,
                "tag": row["tag"],
                "digest": fingerprint(row),
                "prompt": ids[0],
                "reply": ids[1],
            }
            print(json.dumps(item, separators=(",", ":")), file=f)


def records():
    rows = []
    seen = set()
    for rec, (group, name, row) in zip(
        map(json.loads, RECORDS.read_text().splitlines()), selected(), strict=True
    ):
        assert (
            rec["group"] == group and rec["source"] == name and rec["tag"] == row["tag"]
        )
        assert rec["digest"] == fingerprint(row)
        assert row["prompt"] not in seen
        seen.add(row["prompt"])
        assert all(
            type(t) is int and 0 <= t < TOTAL for t in rec["prompt"] + rec["reply"]
        )
        rows.append(rec)
    assert len(rows) == 155 and len([r for r in rows if r["group"] == "fit"]) == 48
    return rows


def ranking(english, output, fit):
    """Rank low IDs and the intersection ahead of unobserved single-source rows."""
    assert all(r["group"] == "fit" for r in fit)
    freq = Counter(t for r in fit for t in r["reply"] if t < TAIL)
    e = {t: i for i, t in enumerate(english)}
    o = set(output)

    # The priors decay with English rank and token ID. Observations saturate
    # after three, so a repeated stock phrase cannot dominate the list.
    def score(t):
        return (
            (1.75 if t < 2048 else 0)
            + (1.0 / (1 + e[t] / WIDTH) if t in e else 0)
            + (1.0 / (1 + t / 75000) if t in o else 0)
            + min(3, freq[t]) * 0.68
        )

    return sorted(set(e) | o | freq.keys(), key=lambda t: (-score(t), t))


def min_blocks(ids, allowed, k=4):
    """Minimum nonempty blocks after the ordinary first token. Misses can end a block."""
    used = n = 0
    for t in ids[1:]:
        if not used:
            n += 1
        used += 1
        if used == k + 1 or (t < TAIL and t not in allowed):
            used = 0
    return n


def arms(data):
    english, output = templates()
    rank = ranking(english, output, [r for r in data if r["group"] == "fit"])
    yield "english", english, False
    yield "output", output, False
    yield "english+input", english, True
    yield "output+input", output, True
    for size in SIZES:
        yield "mixed", rank[:size], False
        yield "mixed+input", rank[:size], True


def screen(data, out, filename="coverage.csv"):
    result = []
    for name, order, adapt in arms(data):
        groups = defaultdict(list)
        old = set(order)
        head, tail = split(order)
        common = set(head)
        for row in data:
            g = row["group"]
            if g == "fit":
                continue
            ids = row["reply"]
            sel = common.union(additions(common, tail, row["prompt"])) if adapt else old
            assert len(sel) == len(order) and min(sel) >= 0 and max(sel) < TAIL
            lost = Counter(t for t in ids if t < TAIL and t not in sel)
            entry = (
                len(ids),
                sum(lost.values()),
                min_blocks(ids, sel),
                len(sel - old),
                sum(v for t, v in lost.items() if t in row["prompt"]),
            )
            groups[g].append(entry)
            if g.startswith("mixed-"):
                groups["everyday"].append(entry)
            if g in ("functions", "edits-last", "edits-first"):
                groups["code"].append(entry)
            groups["all"].append(entry)
        for group, items in groups.items():
            ntok, miss, blocks, new, copied = zip(*items, strict=True)
            n = sum(ntok)
            ideal = sum((l - 1 + 4) // 5 for l in ntok)
            result.append(
                {
                    "group": group,
                    "arm": name,
                    "rows": len(order),
                    "requests": len(items),
                    "tokens": n,
                    "missing": sum(miss),
                    "input_misses": sum(copied),
                    "coverage_pct": round(100 * (1 - sum(miss) / n), 4),
                    "min_blocks": sum(blocks),
                    "without_restriction": ideal,
                    "extra_blocks": sum(blocks) - ideal,
                    "median_inserted": statistics.median(new),
                    "max_inserted": max(new),
                }
            )
    with (out / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for r in result:
        if r["group"] == "all":
            print(
                f"{r['arm']:<15} {r['rows']:6d}  {r['coverage_pct']:7.3f}%  {r['missing']:5d} misses, {r['extra_blocks']:5d} extra ideal blocks"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--retokenize",
        type=Path,
        help="Explicitly rebuild token IDs from the pinned tokenizer.",
    )
    ap.add_argument("--out", type=Path, default=HERE)
    args = ap.parse_args()
    if args.retokenize:
        encode(args.retokenize)
    screen(records(), args.out)
