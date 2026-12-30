"""Per-task and grouped, endpoint-to-endpoint results for two measured profiles."""

import ast
import csv
import re
import sys

from compare import read, root


def parsed(reply):
    s = reply.strip()
    m = re.fullmatch(r"\x60{3}(?:python|py)?\s*\n?(.*?)\s*\x60{3}", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    try:
        return ast.dump(ast.parse(s))
    except (SyntaxError, ValueError, RecursionError):
        return None


def metrics(first, second, suite):
    a, b = read(first, suite), read(second, suite)
    assert len(a) == len(b) == 6
    for i, (x, y) in enumerate(zip(a, b), start=1):
        assert x["task"] == y["task"] and x["prompt"] == y["prompt"]
        left = x["requests"][0]
        right = y["requests"][0]
        s, t = left["reply"], right["reply"]
        left_tree, right_tree = (
            (parsed(s), parsed(t)) if suite != "mixed" else (None, None)
        )
        yield {
            "first": first,
            "second": second,
            "suite": suite,
            "case": i,
            "input": x["prompt"],
            "first_tokens": x["gen"],
            "second_tokens": y["gen"],
            "first_ms": x["e2e_ms"],
            "second_ms": y["e2e_ms"],
            "speedup": round(x["e2e_ms"] / y["e2e_ms"], 4),
            "same_text": s == t,
            "same_python_ast": left_tree is not None and left_tree == right_tree,
            "first_decode": x["decode_tps"],
            "second_decode": y["decode_tps"],
            "first_cached": left.get("cached"),
            "second_cached": right.get("cached"),
        }


def report(name, rows):
    a, b = [sum(r[col] for r in rows) / 1000 for col in ("first_ms", "second_ms")]
    exact = sum(r["same_text"] for r in rows)
    same = (
        sum(r["same_python_ast"] for r in rows)
        if not any(r["suite"] == "mixed" for r in rows)
        else "-"
    )
    print(
        f"{name:18s} n={len(rows):2d} text={exact:2d} AST={same!s:>2}  {a:.3f}s -> {b:.3f}s   {a / b:.2f}x   {100 * (1 - b / a):+.1f}% saved"
    )


if __name__ == "__main__":
    first, second = sys.argv[1:3]
    assert all(re.fullmatch(r"[A-Za-z0-9_-]+", tag) for tag in (first, second))
    output = []
    for suite in (
        "edits",
        "fresh",
        "new_code",
        "writing",
        "transfer",
        "holdout",
        "mixed",
    ):
        if all((root / f"{t}-{suite}.jsonl").exists() for t in (first, second)):
            rows = list(metrics(first, second, suite))
            output.extend(rows)
            report(suite, rows)
    for group, rows in [
        (
            "unseen generation",
            [r for r in output if r["suite"] in ("holdout", "mixed")],
        ),
        ("all edits", [r for r in output if r["suite"] in ("edits", "fresh")]),
        (
            "all generation",
            [r for r in output if r["suite"] in ("new_code", "writing")],
        ),
        (
            "generation excl #5",
            [
                r
                for r in output
                if r["suite"] == "new_code"
                or (r["suite"] == "writing" and r["case"] != 5)
            ],
        ),
    ]:
        if rows:
            report(group, rows)
    with (root.parent / f"pairs-{first}-{second}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
