"""Compare corresponding prompts and complete replies from local runs."""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent / "results"


def read(tag, work):
    return list(
        map(json.loads, (root / (tag + "-" + work + ".jsonl")).read_text().splitlines())
    )


if __name__ == "__main__":
    base, *others = sys.argv[1:]
    for name in others:
        for work in ("edits", "new_code", "fresh", "writing"):
            if not all(
                (root / (t + "-" + work + ".jsonl")).exists() for t in [base, name]
            ):
                continue
            a, b = read(base, work), read(name, work)
            assert len(a) == len(b) == 6
            equal = []
            for l, r in zip(a, b):
                assert l["task"] == r["task"]
                equal.append(l["requests"][0]["reply"] == r["requests"][0]["reply"])
            s1, s2 = (sum(r["e2e_ms"] for r in group) / 1000 for group in (a, b))
            print(
                base,
                name,
                work,
                sum(equal),
                "identical",
                f"{s1:.3f}s to {s2:.3f}s",
                f"{s1 / s2:.2f}x, {(1 - s2 / s1) * 100:+.1f}% time saved",
            )
            if not all(equal):
                print(
                    "Changed response numbers",
                    [i + 1 for i, ok in enumerate(equal) if not ok],
                )
