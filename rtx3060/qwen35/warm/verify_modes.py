"""Check quick and regular verification with otherwise identical settings."""

import argparse
import json
import re
import sys
from pathlib import Path

from messages import request
from run import FIVE


def check(tag):
    endpoint = Path(tag + ".local").resolve()
    sys.path.insert(0, str(endpoint.parent))
    from ready9 import options

    cfg = json.loads(endpoint.read_text())
    results = {}
    queries = [
        ("normal", False, 0.7),
        ("quick", True, 0.7),
        ("quick", False, 0.7),
        ("normal", False, 0.7),
        ("draft", True, 0.7),
        ("write", False, 0.7),
        ("write", False, 0.7),
        ("draft", True, 0.7),
        ("normal", False, 0.0),
        ("normal", True, 0.0),
        ("quick", True, 0.7),
        ("normal", False, 0.7),
    ]
    with Path(tag + ".trace").open("x") as out:
        for mode, flag, temp in queries:
            params = options(mode)
            params.pop("vllm_xargs", None)
            case = mode + str(flag) if temp else "greedy"
            r = request(
                cfg,
                [{"role": "user", "content": FIVE[0]}],
                temp,
                359,
                160,
                quick=flag,
                params=params,
            )
            print(
                json.dumps(dict(case=case, quick=flag, params=params, **r)),
                file=out,
                flush=True,
            )
            if results.setdefault(case, r["reply"]) != r["reply"]:
                raise RuntimeError("Inconsistent settings for " + case)
    assert results["quickTrue"] != results["quickFalse"]
    assert results["draftTrue"] != results["writeFalse"]
    print(
        "Stable on switching, greedy guard passed and the quick flag changed each sample."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    args = p.parse_args()
    assert re.fullmatch("[a-zA-Z0-9_-]+", args.tag)
    check(args.tag)
