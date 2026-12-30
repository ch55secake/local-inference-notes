"""A paired, single-stream comparison of speculative lengths. Run in the staged directory."""

import argparse
import itertools
import json
import re
from pathlib import Path
from statistics import median

from run import repeated, suite
from tasks import check, tests
from track import read_config, take


def deck(name):
    if name == "contrast":
        for i, (kind, prompt) in enumerate(
            json.loads(Path("contrast.json").read_text())
        ):
            yield f"{kind}-{i + 1}", prompt, 849200 + i, 256, None
    elif name == "fresh":
        for i, (kind, prompt) in enumerate(json.loads(Path("fresh.json").read_text())):
            yield f"{kind}-{i + 1}", prompt, 922240 + i, 1024, None
    elif name in ("patches", "updates", "placement"):
        for i, (function, instruction, source, changes) in enumerate(
            json.loads(Path(name + ".json").read_text())
        ):
            after = source
            for old, new in changes:
                if old not in after or (name == "patches" and after.count(old) != 1):
                    raise ValueError(function)
                after = after.replace(old, new)
            prompt = (
                instruction
                + " Return the entire edited Python function exactly, including its signature and any comments. Keep all other text, blank lines and indentation unchanged. No code fences or prose.\n\n"
                + source
            )
            yield (
                f"{function}-{i + 1}",
                prompt,
                {"patches": 501840, "updates": 930570, "placement": 964800}[name] + i,
                768,
                after,
            )
    elif name == "fiction":
        for i, prompt in enumerate(json.loads(Path("fiction.json").read_text())):
            yield f"fiction-{i + 1}", prompt, 730220 + i, 768, None
    elif name == "hold":
        for i, (kind, prompt) in enumerate(json.loads(Path("cases.json").read_text())):
            yield f"{kind}-{i + 1}", prompt, 903170 + i, 1536, None
    elif name == "edits":
        from edits import edits

        for i, (kind, prompt, expected) in enumerate(edits()):
            yield f"{kind}-{i + 1}", prompt, 641280 + i, 256, expected
    elif name == "audit":
        for i, (kind, prompt, expected) in enumerate(tests()):
            yield f"{kind}-{i + 1}", prompt, 44201 + i, 96, expected
    elif name == "prime":
        for i in range(2):
            yield (
                str(i),
                "Describe an early train journey in two paragraphs.",
                359,
                48,
                None,
            )
    else:
        for case, prompt, seed, cap in suite(name):
            yield case, prompt, seed, cap, None


def parse_widths(text):
    return [-1 if c == "a" else int(c) for c in text]


def orders(choices):
    if len(choices) == 3:
        a, b, c = choices
        return [(a, b, c), (b, c, a), (c, a, b), (c, b, a), (a, c, b), (b, a, c)]
    return list(itertools.permutations(choices))


def generate(name, widths, repeats, limit, greedy):
    candidates = list(deck(name))
    orderset = orders(widths)
    for rep in range(repeats):
        for i, (case, prompt, seed, cap, expected) in enumerate(candidates):
            order = orderset[(i + rep * len(orderset) // 2) % len(orderset)]
            for idx, k in enumerate(order):
                yield {
                    "suite": name,
                    "case": case,
                    "rep": rep,
                    "k": k,
                    "ordinal": idx,
                    "text": prompt,
                    "temperature": 0 if greedy else 0.7,
                    "seed": seed,
                    "cap": limit or cap,
                    "expected": expected,
                }


def measure(host, item):
    k = item["k"]
    tag = f"{item['suite']}-{item['case']}-{item['rep']}-k{k}"
    opt = {"vllm_xargs": {"rake_steps": k}} if k else None
    row = take(
        host,
        tag,
        item["text"],
        item["temperature"],
        item["seed"],
        item["cap"],
        False,
        opt,
    )
    ct = row["counts"]
    drafts = ct.get("drafts", 0)
    if not row["isolated"] or row["quick"] or row["cached"]:
        raise ValueError("This was not an isolated, uncached, normal-mode request.")
    if (
        (k != -1 and ct["draft_tokens"] != (k or 4) * drafts)
        or (k == -1 and not 2 * drafts <= ct["draft_tokens"] <= 8 * drafts)
        or ct.get("verified_tokens") != ct["draft_tokens"]
    ):
        raise ValueError(f"Inconsistent draft counters for k={k}: {ct}")
    row.update(
        {a: item[a] for a in ("suite", "case", "rep", "ordinal", "k", "expected")}
    )
    row["dup12"], row["max_copy"] = repeated(row["reply"])
    row["max_gap_ms"] = round(
        max(
            (b - a for a, b in itertools.pairwise(row["visible_chunks_ms"])), default=0
        ),
        4,
    )
    if item["expected"] is not None:
        row["correct"] = row["finish"] == "stop" and check(
            row["reply"], item["expected"]
        )
    return row


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("server")
    p.add_argument("path", type=Path)
    p.add_argument(
        "name",
        choices=[
            "prime",
            "sweep",
            "five",
            "short",
            "final",
            "blind",
            "hold",
            "contrast",
            "audit",
            "edits",
            "fiction",
            "patches",
            "updates",
            "fresh",
        ],
    )
    p.add_argument("--widths", default="432")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--cap", type=int)
    p.add_argument("--greedy", action="store_true")
    args = p.parse_args()
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", args.server)
        or not re.fullmatch("[023468a]{1,3}", args.widths)
        or len(set(args.widths)) != len(args.widths)
    ):
        p.error("Invalid server tag or widths.")
    if args.repeats < 1 or (args.cap is not None and not 0 < args.cap < 4096):
        p.error("Invalid repeats or cap.")
    host = read_config(args.server)
    rows = []
    widths = parse_widths(args.widths)
    with args.path.open("x") as out:
        for item in generate(args.name, widths, args.repeats, args.cap, args.greedy):
            row = measure(host, item)
            print(
                json.dumps(row, separators=(",", ":"), ensure_ascii=False),
                file=out,
                flush=True,
            )
            rows.append(row)
    for k in widths:
        group = [r for r in rows if r["k"] == k]
        seconds = sum(r["e2e_ms"] for r in group) / 1000
        tokens = sum(r["generated"] for r in group)
        print(
            "width",
            k,
            "time",
            round(seconds, 3),
            "tokens",
            tokens,
            "rate",
            round(tokens / seconds, 2),
            "median first text",
            round(median(r["visible_ms"] for r in group), 1),
            "max gap",
            round(max(r["max_gap_ms"] for r in group), 1),
            "pass",
            sum(r.get("correct", False) for r in group)
            if args.name in ("audit", "edits", "patches", "updates")
            else "-",
        )
    grouped = [rows[i : i + len(widths)] for i in range(0, len(rows), len(widths))]
    print(
        "Identical in all arms",
        sum(len({r["reply"] for r in g}) == 1 for g in grouped),
        "of",
        len(grouped),
    )


if __name__ == "__main__":
    run()
