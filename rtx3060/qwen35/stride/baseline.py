"""Check whether the four-token control reproduces earlier Sprint replies."""

import json
from pathlib import Path

from analyse import validate, write

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "warm" / "data"


def check(name, path, old_name, mode):
    old = {
        r["case"]: r
        for r in map(json.loads, (OLD / (old_name + ".jsonl")).read_text().splitlines())
        if r["mode"] == mode
    }
    current = {
        r["case"]: validate(r)
        for r in map(json.loads, path.read_text().splitlines())
        if r["k"] == 4 and r["rep"] == 0
    }
    if not old or old.keys() != current.keys():
        raise ValueError("Missing matched prompt")
    for key, r in current.items():
        prior = old[key]
        if not all(
            prior[f] == r[f]
            for f in ("prompt", "temperature", "seed", "limit", "input_tokens")
        ):
            raise ValueError("Changed settings for " + key)
        yield {
            "run": name,
            "case": key,
            "previous": old_name,
            "equal": all(prior[f] == r[f] for f in ("reply", "generated", "finish")),
            "old_tokens": prior["generated"],
            "new_tokens": r["generated"],
            "old_ms": prior["e2e_ms"],
            "new_ms": r["e2e_ms"],
            "same_drafts": prior["counts"]["drafts"] == r["counts"]["drafts"],
        }


def main():
    output = []
    for name, ref, mode in [
        ("control", "wsfix", "g"),
        ("essays", "wsfive", "b"),
        ("everyday", "wsstrict", "b"),
    ]:
        path = HERE / "data" / (name + ".jsonl")
        if path.is_file():
            rows = list(check(name, path, ref, mode))
            print(name, sum(r["equal"] for r in rows), "identical of", len(rows))
            output.extend(rows)
    if output:
        write(HERE / "baseline.csv", output)


if __name__ == "__main__":
    main()
