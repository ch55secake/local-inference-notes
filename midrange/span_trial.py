"""Pair verified source proposals with MTP on independently cached Python archives."""

import argparse
import itertools
import json
import random
import re
import time
from contextlib import contextmanager
from pathlib import Path

import function_check
import input_trial
import probe
import source_trials
from workload import SIZES, messages, read_config, run_one, suffix_length

TRIAL = 184231


def design(size):
    """Each route goes first 12 times and uses each archive 12 times."""
    schedule = list(itertools.product((0, 1), (0, 1))) * 6
    random.Random(TRIAL + size).shuffle(schedule)
    for i, (slot, method) in enumerate(schedule):
        for order in (0, 1):
            yield i, order, slot ^ order, ("neural", "source")[method ^ order]


def tasks(size, files, backoff=False):
    plan = list(function_check.plan(size, files))
    for slot in (0, 1):
        yield "load", slot, slot, "neural", plan[0]
    questions = list(source_trials.cases(size, files))

    def ask(index, width, temp):
        name, _, text, suffix, answer, _ = questions[index]
        return name, messages(text + suffix), suffix, 751, 24, temp, answer, width

    # Compile the prompt scan on a separate, short-output request.
    for slot, mode in enumerate(("neural", "source")):
        yield (
            "warm",
            slot,
            slot,
            mode,
            ask(3, 7 if backoff and mode == "source" else 6, 0),
        )
    for i, order, slot, mode in design(size):
        task = plan[i + 1]
        if backoff and mode == "source":
            task = (*task[:-1], 7)
        yield "edit", order, slot, mode, task
    # Even an explicit marker must be ignored for sampled requests.
    for slot, mode in enumerate(("source", "neural")):
        yield (
            "sample",
            slot,
            slot,
            mode,
            ask(6, 7 if backoff and mode == "source" else 6, 0.7),
        )


def configured(size, files, source_width):
    """Keep every prompt fixed when raising the number of proposed tokens."""
    if source_width not in (6, 7, 13):
        raise ValueError("Unsupported source width")
    for phase, order, slot, mode, task in tasks(size, files, source_width != 6):
        if mode == "source":
            task = (*task[:-1], source_width)
        yield phase, order, slot, mode, task


@contextmanager
def proposal(mode, keep_file=False):
    original = probe.request

    def send(*args, params, **kwargs):
        opts = {**params["vllm_xargs"], "rake_proposal": mode}
        if keep_file:
            opts["rake_keep_file"] = 1
        return original(*args, params={**params, "vllm_xargs": opts}, **kwargs)

    try:
        probe.request = send
        yield
    finally:
        probe.request = original


def identity(size, phase, slot, mode, key):
    return f"{size}-{phase}-{slot}-{mode}-{key}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--keep-file",
        action="store_true",
        help="Refresh both active file paths after each request",
    )
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--backoff", action="store_true")
    switches.add_argument("--thirteen", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        parser.error("Invalid endpoint")
    server = read_config(args.name)
    files = (
        json.loads(args.source.read_text()) if args.source else source_trials.collect()
    )
    with args.out.open("x") as out, input_trial.use_blocks():
        for size in SIZES:
            width = 13 if args.thirteen else (7 if args.backoff else 6)
            for phase, order, slot, mode, task in configured(size, files, width):
                key, turns, hint, seed, cap, temp, answer, k = task
                start = time.perf_counter()
                tail = suffix_length(server[0], hint)
                elapsed = 1000 * (time.perf_counter() - start)
                if not tail:
                    raise ValueError("No suffix length")
                with proposal(mode, args.keep_file):
                    row = run_one(
                        server,
                        identity(size, phase, slot, mode, key),
                        turns,
                        seed,
                        cap,
                        temp,
                        answer,
                        k,
                        kind=key,
                        phase=phase,
                        slot=slot,
                        order=order,
                        mode=mode,
                        size=size,
                        tail_tokens=tail,
                        hint_ms=round(elapsed, 4),
                        salt=f"proposal-{size}-{slot}",
                    )
                if args.keep_file:
                    row["keep_file"] = 1
                print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
