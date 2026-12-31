"""Test file checkpoint priority when alternating two conversations on one log."""

import argparse
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import input_trial
import recall
import turn_trial
from probe import read_config, run_one
from workload import suffix_length


def design(size, repeat=False):
    """First compare at 49K. Reverse the order and use another log on repetition."""
    if size not in (49152, 65536):
        raise ValueError("Unexpected file size")
    for order in (0, 1):
        keep = order ^ int(repeat)
        seed = turn_trial.TRIAL + int(repeat) * 419
        seq = turn_trial.steps(size, *recall.archive(size, seed))
        row = None
        while True:
            try:
                key, turns, hint, expected, limit, meta = seq.send(row)
            except StopIteration:
                break
            meta.update(
                order=order,
                keep=keep,
                repeat=int(repeat),
                salt=f"root-{size}-{int(repeat)}-{keep}-{meta['slot']}",
            )
            row = yield f"{keep}-{key}", turns, hint, expected, limit, meta


@contextmanager
def priority(keep):
    import probe

    original = probe.request

    def submit(*args, params, **kwargs):
        flags = {**params["vllm_xargs"], "rake_keep_file": keep}
        return original(*args, params={**params, "vllm_xargs": flags}, **kwargs)

    try:
        probe.request = submit
        yield
    finally:
        probe.request = original


def validate(rows, require):
    size = rows[0]["size"]
    seq = design(size, bool(rows[0]["repeat"]))
    prev = None
    require(len(rows) == 4 + 8 * len(turn_trial.QUESTIONS), "file priority chat count")
    for r in rows:
        key, turns, hint, expected, limit, meta = seq.send(prev)
        require(
            r["case"] == key
            and all(r[k] == v for k, v in meta.items())
            and r["sha256"]
            == hashlib.sha256(
                json.dumps(turns, ensure_ascii=False).encode()
            ).hexdigest()
            and (r["seed"], r["limit"], r["expected"], r["drafts"], r["temperature"])
            == (731, limit, expected, 4, 0)
            and bool(hint) == ("tail_tokens" in r)
            and (r["kind"] != "load" or r["reused"] == 0)
            and size - 2048 < r["input_tokens"] < size + 3000,
            key,
        )
        prev = r
    require(next(seq, None) is None, "missing root trial")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("out", type=Path)
    p.add_argument("--size", choices=(49152, 65536), type=int, default=49152)
    p.add_argument("--repeat", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or not all(
        os.environ.get(k) == "1" for k in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        p.error("Use the supervised local worker")
    server = read_config(args.name)
    seq = design(args.size, args.repeat)
    row = None
    with args.out.open("x") as out, input_trial.use_blocks():
        while True:
            try:
                key, turns, hint, answer, limit, meta = seq.send(row)
            except StopIteration:
                break
            if hint:
                start = time.perf_counter()
                length = suffix_length(server[0], hint)
                if not length:
                    raise ValueError("Missing tail length")
                meta.update(
                    tail_tokens=length,
                    hint_ms=round(1000 * (time.perf_counter() - start), 4),
                )
            with priority(meta["keep"]):
                row = run_one(server, key, turns, 731, limit, 0, answer, 4, **meta)
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)


if __name__ == "__main__":
    main()
