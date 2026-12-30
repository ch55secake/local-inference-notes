"""Paired totals over defined, non-overlapping tasks and cross-run text checks."""

import json
from functools import lru_cache
from pathlib import Path

from analyse import compare, group_pairs, validate, write

HERE = Path(__file__).resolve().parent


@lru_cache
def observations(run):
    return [
        validate(r)
        for r in map(
            json.loads, (HERE / "data" / f"{run}.jsonl").read_text().splitlines()
        )
    ]


SETS = {
    "daily": (["everyday", "hold"], [4, 3, 2]),
    "greedy_stories": (["greedy/story", "fiction"], [4, 3, 2]),
    "greedy_edits": (["editg", "patches"], [4, 3, 2]),
    "longer_edits": (["xsmall", "xpatches"], [4, 6, 8]),
    "all_function_edits": (["xpatches", "xconfirm"], [4, 6]),
    "unseen_edits": (["xnew"], [4, 8, -1]),
    "unseen_code": (["xfresh/code"], [4, -1]),
    "unseen_stories": (["xfresh/story"], [4, -1]),
    "unseen_all": (["xfresh", "xnew"], [4, -1]),
}

CROSS = [
    ("edits", "editsback", (4, 3, 2)),
    ("control", "xdefault", (4,)),
    ("patches", "xpatches", (4,)),
    ("xpatches", "xback", (4, 6, 8)),
    ("editg", "xsmall", (4,)),
    ("xnew", "xconfirm", (4,)),
    ("greedy", "xgreedy", (4,)),
    ("fiction", "xstories", (4, 2)),
    ("hold", "xnormal", (4,)),
]


def combine(keys, arms):
    pairs = []
    prompts = set()
    temps = set()
    for text in keys:
        name, _, prefix = text.partition("/")
        selected = [
            r
            for r in observations(name)
            if r["k"] in arms and (not prefix or r["case"].startswith(prefix + "-"))
        ]
        for pair in group_pairs(selected):
            base = pair[4]
            if set(pair) != set(arms) or base["prompt"] in prompts or base["rep"] != 0:
                raise ValueError("Missing arm or repeated prompt")
            prompts.add(base["prompt"])
            temps.add(base["temperature"])
            pairs.append(
                {k: dict(r, case=name + "-" + r["case"]) for k, r in pair.items()}
            )
    if len(temps) != 1:
        raise ValueError("Changed sampling mode")
    return pairs


def consistency(left, right, arms):
    a = {(r["prompt"], r["k"]): r for r in observations(left) if r["k"] in arms}
    b = {(r["prompt"], r["k"]): r for r in observations(right) if r["k"] in arms}
    if a.keys() != b.keys():
        raise ValueError("Different control prompts")
    for k in arms:
        keys = [v for v in a if v[1] == k]
        if not keys or not all(
            a[v][f] == b[v][f]
            for v in keys
            for f in ("temperature", "seed", "limit", "input_tokens")
        ):
            raise ValueError("Different control settings")
        yield {
            "left": left,
            "right": right,
            "arm": k,
            "requests": len(keys),
            "same": sum(
                all(a[v][f] == b[v][f] for f in ("generated", "finish", "reply"))
                for v in keys
            ),
            "left_s": sum(a[v]["e2e_ms"] for v in keys) / 1000,
            "right_s": sum(b[v]["e2e_ms"] for v in keys) / 1000,
        }


def main():
    available = {p.stem for p in (HERE / "data").glob("*.jsonl")}
    all_rows = []
    for label, (runs, arms) in SETS.items():
        if any(n.split("/")[0] not in available for n in runs):
            continue
        pairs = combine(runs, arms)
        for arm in arms:
            row = compare(pairs, arm, 4)
            all_rows.append({"set": label, **row})
            print(
                label,
                arm,
                round(row["tps"], 1),
                round(row["seconds"], 3),
                "s",
                row["same"],
                "identical of",
                len(pairs),
            )
    matched = [
        row
        for a, b, arms in CROSS
        if {a, b} <= available
        for row in consistency(a, b, arms)
    ]
    if all_rows:
        write(HERE / "combined.csv", all_rows)
    if matched:
        write(HERE / "repeat.csv", matched)


if __name__ == "__main__":
    main()
