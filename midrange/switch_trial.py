"""Vary the previous-file policy on the same BF16 engine with fresh archives."""

import argparse
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

import input_trial
import probe
from workload import document, messages, question, read_config, run_one, suffix_length

# Six new documents. Both cases sum to 163,840 input positions.
# Reverse the order of the two policies on the second set.
SCENARIOS = {
    "cycle": (72124, (65536, 65536, 32768), "ABCABCABC", ("one", "two")),
    "mixed": (81256, (49152, 65536, 49152), "ABABCACBC", ("two", "one")),
}


def schedule(*, rejected=False):
    # A clean cache namespace separates the recorded trial from the
    # discarded first attempt, even when reusing the running process.
    prefix = "cycle" if rejected else "verified"
    for label, (trial, sizes, order, policies) in SCENARIOS.items():
        for policy in policies:
            for step, file in enumerate(order, 1):
                index = "ABC".index(file)
                visit = order[:step].count(file)
                flag = ("willow", "amber", "harbour")[visit - 1]
                yield {
                    "case": f"{label}-{policy}-{step}",
                    "scenario": label,
                    "step": step,
                    "visit": visit,
                    "kind": flag,
                    "document": file,
                    "trial": trial + index,
                    "size": sizes[index],
                    "policy": policy,
                    "salt": f"{prefix}-{label}-{policy}",
                }


def checks(prefix):
    """Small controls on the same worker, outside both timed sequences."""
    first = {"settings": 70234, "check": 70236}[prefix]
    for i, policy in enumerate(("one", "two")):
        yield {
            "case": f"test-{policy}",
            "policy": policy,
            "kind": "willow",
            "trial": first + i,
            "size": 16384,
            "salt": f"{prefix}-{policy}",
        }


@contextmanager
def use(policy):
    if policy not in ("one", "two", "anchors", "spread", "during"):
        raise ValueError(policy)
    request = probe.request

    def send(*args, params, **options):
        # The server schema coerces a JSON true to integer 1. The scheduler
        # tests Boolean identity. Its default (field absent) enables the rule.
        flags = dict(params["vllm_xargs"])
        flags.pop("rake_keep_two", None)
        flags.pop("rake_anchors", None)
        if policy == "anchors":
            flags["rake_anchors"] = "tail"
        if policy in ("spread", "during"):
            flags["rake_anchors"] = policy
        if policy == "one":
            flags["rake_keep_two"] = 0
        return request(*args, params={**params, "vllm_xargs": flags}, **options)

    try:
        probe.request = send
        yield
    finally:
        probe.request = request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--check-policy", choices=("settings", "check"))
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid endpoint")
    server = read_config(args.name)
    records = {}
    plan = checks(args.check_policy) if args.check_policy else schedule()
    with args.out.open("x") as out, input_trial.use_blocks():
        for target in plan:
            tag = target["trial"]
            if tag not in records:
                records[tag] = document(server[0], target["size"], tag)
            base, keys, lines = records[tag]
            tail = question(target["kind"])
            start = time.perf_counter()
            tokens = suffix_length(server[0], tail)
            elapsed = (time.perf_counter() - start) * 1000
            with use(target["policy"]):
                row = run_one(
                    server,
                    target.pop("case"),
                    messages(base + tail),
                    751,
                    24,
                    0,
                    keys[target["kind"]],
                    4,
                    **target,
                    lines=lines,
                    tail_tokens=tokens,
                    hint_ms=round(elapsed, 4),
                )
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
