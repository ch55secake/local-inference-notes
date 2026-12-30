"""Exercise request slot reuse and per-request switching on a private server."""

import argparse
import json
import re
from pathlib import Path

from messages import request
from trial import CASES


def check(tag):
    cfg = json.loads(Path(f"{tag}.local").read_text())
    out = Path(tag + ".modes")
    results = {}
    with out.open("x") as f:
        for i, (quick, temp) in enumerate(
            [
                (False, 0.7),
                (True, 0.7),
                (False, 0.7),
                (False, 0),
                (True, 0),
                (True, 0.7),
                (False, 0.7),
            ]
        ):
            x = request(
                cfg,
                [{"role": "user", "content": CASES["c"]}],
                temp,
                359,
                160,
                quick=quick,
            )
            print(json.dumps({"quick": quick, **x}), file=f, flush=True)
            kind = ("quick" if quick else "block") if temp else "greedy"
            assert results.setdefault(kind, x["reply"]) == x["reply"], (kind, i)
            print(i, kind, round(x["decode_tps"], 1), flush=True)
    if results["quick"] == results["block"]:
        raise RuntimeError(
            "No evidence that a marked request used a different verifier"
        )
    print(
        "Repeated requests matched within each setting. Greedy matched with or without the request flag."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    a = p.parse_args()
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", a.tag)
    check(a.tag)
