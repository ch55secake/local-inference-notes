"""Audit the support bound against raw vLLM token IDs. No GPU is needed."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import analyse
import bank
import screen
import stage

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "rendered.jsonl"


def format_message(text):
    """Pinned 4B template for one text-only user turn with thinking disabled."""
    return (
        "<|im_start|>user\n" + text.strip() + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def encode(tokenizer_path, destination):
    """Optional rebuild from tokenizer metadata. Never load weights."""
    from tokenizers import Tokenizer

    screen.file_digest(
        tokenizer_path,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    )
    tok = Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    with destination.open("w") as out:
        for row in stage.prompts():
            text = format_message(row["prompt"])
            ids = tok.encode(text, add_special_tokens=False).ids
            record = {
                "case": row["case"],
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                "ids": ids,
            }
            print(json.dumps(record, separators=(",", ":")), file=out)


def inputs(deck, file=PROMPTS):
    by_case = {}
    for row, item in zip(deck, analyse.read(file), strict=True):
        text = format_message(row["prompt"])
        assert item["case"] == row["case"] and item["case"] not in by_case
        assert item["sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert all(type(t) is int and 0 <= t < screen.TOTAL for t in item["ids"])
        if "prompt_tokens" in row:
            assert row["prompt_tokens"] == len(item["ids"]), item["case"]
        by_case[item["case"]] = item["ids"]
    return by_case


@lru_cache(maxsize=10)
def lists(rows):
    result = {}
    for name, order in stage.orders(rows).items():
        head, rest = bank.split(order)
        result[name] = frozenset(head), rest
    return result


def support(arm, prompt, rows):
    name = arm.removesuffix("+input")
    core, tail = lists(rows)[name]
    selected = bank.additions(core, tail, prompt) if name != arm else tail
    return core.union(selected), len(set(selected) - set(tail))


def audit(r, allowed):
    """A terminal step may be truncated. Its displayed IDs are still a prefix."""
    tokens, k = r["ids"], r["k"]
    endpoints = [c for _, c in r["chunks"]]
    steps = int(r["counts"]["drafts"])
    assert endpoints[0] == 1 and endpoints[-1] == len(tokens)
    assert len(endpoints) == 1 + steps
    assert all(1 <= b - a <= k + 1 for a, b in pairwise(endpoints))
    missing = {i for i, t in enumerate(tokens) if t < bank.TAIL and t not in allowed}
    ends = {i - 1 for i in endpoints}
    assert missing.issubset(ends), (r["case"], missing - ends)
    early = {b - 1 for a, b in pairwise(endpoints[:-1]) if b - a < k + 1}
    ideal = (len(tokens) - 1 + k) // (k + 1)
    bound = screen.min_blocks(tokens, allowed, k)
    assert ideal <= bound <= steps
    return {
        "requests": 1,
        "tokens": len(tokens),
        "missing": len(missing),
        "missing_first": int(0 in missing),
        "missing_last": int(len(tokens) - 1 in missing),
        "short": len(early),
        "short_missing": len(early & missing),
        "steps": steps,
        "bound": bound,
        "unrestricted": ideal,
        "forced_extra": bound - ideal,
        "above_bound": steps - bound,
    }


def study(folder, prompts, traces):
    config = json.loads((folder / "experiment.json").read_text())
    groups = defaultdict(Counter)
    for r in traces:
        prompt = prompts[r["case"]]
        assert len(prompt) == r["input_tokens"]
        if "input_ids" in r:
            assert r["input_ids"] == prompt
        if "input_hash" in r:
            assert (
                r["input_hash"]
                == hashlib.sha256(
                    json.dumps(prompt, separators=(",", ":")).encode()
                ).hexdigest()
            )
        allowed, inserted = support(r["arm"], prompt, config["rows"])
        assert r["inserted"] == inserted, r["case"]
        counts = audit(r, allowed)
        groups[r["group"], r["arm"], r["k"]].update(counts)
    for (group, arm, k), counts in groups.items():
        yield {
            "run": folder.name,
            "group": group,
            "arm": arm,
            "k": k,
            **counts,
            "forced_pct": 100 * counts["short_missing"] / counts["short"]
            if counts["short"]
            else None,
        }


def main(out):
    deck = list(stage.prompts())
    prompts = inputs(deck)
    results = []
    for folder in sorted(analyse.DATA.iterdir()):
        if not (folder / "experiment.json").is_file():
            continue
        traces = analyse.capture(folder, deck, analyse.answers())
        results.extend(study(folder, prompts, traces))
    assert results
    analyse.write(out / "observed.csv", results)
    print(
        f"{sum(i['requests'] for i in results):,} requests, "
        f"{sum(i['steps'] for i in results):,} verification steps. "
        "All excluded tokens occurred at block boundaries."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if args.tokenizer:
        encode(args.tokenizer, args.out / PROMPTS.name)
    else:
        main(args.out)
