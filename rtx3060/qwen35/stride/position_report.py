"""Read and score the instruction-order comparison. No generated code is executed."""

from math import comb
from pathlib import Path

from analyse import compare, write
from placement import ARMS, load

HERE = Path(__file__).resolve().parent


def split(rows):
    groups = {"earlier": [], "fresh": []}
    for i in range(0, len(rows), 4):
        records = rows[i : i + 4]
        block = {(r["suite"].split("-")[-1], r["k"]): r for r in records}
        if (
            set(block) != set(ARMS)
            or len({(r["case"], r["expected"], r["seed"]) for r in records}) != 1
        ):
            raise ValueError("Incomplete comparison")
        groups[
            "fresh" if records[0]["suite"].startswith("placement-") else "earlier"
        ].append(block)
    return groups


def by_order(blocks, k):
    return [{p: b[p, k] for p in ("first", "last")} for b in blocks]


def by_width(blocks, p):
    return [{k: b[p, k] for k in (4, 6)} for b in blocks]


def test_pair(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / (2**n))


def comparison(pairs, base, arm):
    a, b = ([r[k] for r in pairs] for k in (base, arm))
    hit = sum(y["correct"] and not x["correct"] for x, y in zip(a, b, strict=True))
    missed = sum(x["correct"] and not y["correct"] for x, y in zip(a, b, strict=True))
    old = sum(x["correct"] for x in a)
    new = sum(y["correct"] for y in b)
    gain = (
        (
            100
            * (
                new * sum(x["e2e_ms"] for x in a) / (old * sum(y["e2e_ms"] for y in b))
                - 1
            )
        )
        if old
        else None
    )
    return dict(
        **compare(pairs, arm, base),
        input_tokens=sum(x["input_tokens"] for x in b),
        regained=hit,
        lost=missed,
        exact_p=test_pair(hit, missed),
        pct_success_rate=gain,
    )


def main():
    groups = split(load())
    rows = []
    groups["all"] = groups["earlier"] + groups["fresh"]
    for name, blocks in groups.items():
        for fixed in [4, 6, "first", "last"]:
            width = type(fixed) is int
            pairs = by_order(blocks, fixed) if width else by_width(blocks, fixed)
            arms = ("first", "last") if width else (4, 6)
            for which in arms:
                s = comparison(pairs, arms[0], which)
                rows.append(dict(group=name, fixed=fixed, **s))
                print(
                    name,
                    fixed,
                    which,
                    s["passed"],
                    "correct",
                    round(s["seconds"], 3),
                    "s",
                    round(s["passed_per_min"], 1),
                    "/min",
                    s["regained"],
                    "regained",
                    s["lost"],
                    "lost",
                    s["same"],
                    "same",
                )
    write(HERE / "position.csv", rows)


if __name__ == "__main__":
    main()
