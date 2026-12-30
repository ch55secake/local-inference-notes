"""Run exact-response checks using the same sampling options as prose."""

import argparse
import json
import re
from pathlib import Path

from run import MODES
from tasks import check, tests
from track import read_config, take


def evaluate(name, modes):
    server = read_config(name)
    data = list(tests())
    counts = dict.fromkeys(modes, 0)
    with Path(name + "checks.jsonl").open("x") as out:
        for i, (task, text, target) in enumerate(data):
            for flag in modes[i % len(modes) :] + modes[: i % len(modes)]:
                quick, temp, params = MODES[flag]
                r = take(
                    server, f"{flag}-task-{i}", text, temp, 44201 + i, 96, quick, params
                )
                if not r["isolated"]:
                    raise RuntimeError("Another request was running")
                ok = r["finish"] == "stop" and check(r["reply"], target)
                counts[flag] += ok
                print(
                    json.dumps(
                        dict(
                            case=i, task=task, mode=flag, target=target, correct=ok, **r
                        )
                    ),
                    file=out,
                    flush=True,
                )
    print(counts, len(data), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("modes")
    args = p.parse_args()
    assert re.fullmatch("[a-zA-Z0-9_-]+", args.name)
    assert set(args.modes) <= MODES.keys() and len(set(args.modes)) == len(args.modes)
    evaluate(args.name, args.modes)
