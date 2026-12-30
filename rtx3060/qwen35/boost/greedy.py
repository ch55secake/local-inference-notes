"""Check the two 9B loading paths on the same short greedy prompts."""

import json
import re
import sys
from pathlib import Path

from messages import cases, request


def sample(server):
    if not re.fullmatch("[a-zA-Z0-9_-]+", server):
        raise ValueError("Invalid server name")
    cfg = json.loads(Path(server + ".local").read_text())
    with open(server + ".greedy", "x") as out:
        for i, (case, turns) in enumerate(cases()):
            if not case.startswith("texts-"):
                continue
            row = request(cfg, turns, 0, 359 + i, 192)
            print(json.dumps({"case": case, **row}), file=out, flush=True)
            print(
                case,
                row["finish"],
                row["generated"],
                round(row["e2e_ms"], 1),
                flush=True,
            )


def compare(left, right):
    a = list(map(json.loads, Path(left).read_text().splitlines()))
    b = list(map(json.loads, Path(right).read_text().splitlines()))
    assert len(a) == len(b) == 6
    assert a[-1]["end"] <= b[0]["start"]
    for i, (r, s) in enumerate(zip(a, b)):
        assert r["case"] == s["case"] == f"texts-{i + 1}"
        assert r["seed"] == s["seed"] == 359 + i
        assert r["temperature"] == s["temperature"] == 0
        assert r["finish"] == s["finish"] == "stop"
        assert r["input_tokens"] == s["input_tokens"]
    equal = [(r, s) for r, s in zip(a, b) if r["reply"] == s["reply"]]
    print(f"{len(equal)} of 6 greedy answers identical.")
    for j in (0, 1):
        print(
            "Identical subset",
            sum(pair[j]["generated"] for pair in equal),
            "tokens in",
            round(sum(pair[j]["e2e_ms"] for pair in equal) / 1000, 3),
            "s",
        )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sample(sys.argv[1])
    else:
        compare(*sys.argv[1:])
