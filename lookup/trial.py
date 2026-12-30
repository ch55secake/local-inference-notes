"""Compare neural and copy proposals on one already loaded, serial engine."""

import json
from pathlib import Path

import engine as lab
import selector

ARMS = ("english@4", "english+input@8", "native@8", "weighted@8")
GROUPS = ("unseen", "new-edits", "edits", "last")
REPEATS = 2
START = 10000


def measure(engine, switch, number, item, label):
    arm, k = lab.unpack(label, 4)
    if item["temperature"] != 0:
        raise ValueError("This trial is greedy")
    start = lab.CLOCK()
    with switch.choose(arm, k, item["temperature"]):
        row = lab.measure(engine, switch, number, item, arm, k)
    row["copy_calls"] = switch.calls
    row["outer_ms"] = round(1000 * (lab.CLOCK() - start), 4)
    return row


def run(engine, bank):
    initial = lab.CLOCK()
    deck = json.loads(Path("lookup.json").read_text())
    jobs = list(lab.plan(deck, GROUPS, ARMS, REPEATS))
    assert len(jobs) == 192 and len(deck) == 96
    assert len({j["prompt"] for j in deck}) == len(deck)
    assert all(t["temperature"] == 0 for t in deck)
    assert len(bank.options) == 1 and "english" in bank.options
    assert engine.vllm_config.model_config.max_model_len == 1536
    switch = selector.Select(engine, bank)
    number = START
    path = Path("copy")
    path.mkdir(mode=0o700)
    print("Starting copy proposals", len(jobs), "sets", flush=True)
    with (path / "prime.jsonl").open("x") as file:
        # Warm both unmodified kernels and both neural controls on a known
        # task. No held-out example is used during priming.
        item = dict(
            next(r for r in deck if r["group"] == "edits"), case="prime-copy", cap=96
        )
        for label in ARMS:
            row = measure(engine, switch, number, item, label)
            print(json.dumps(row, separators=(",", ":")), file=file, flush=True)
            print("Copy prime", label, row["generated"], row["copy_calls"], flush=True)
            number += 1
    meta = {
        "prime_s": round(lab.CLOCK() - initial, 3),
        "arms": ARMS,
        "groups": GROUPS,
        "repeats": REPEATS,
        "native_min": 1,
        "native_max": 5,
        "alignment_window": 12,
        "gaps": False,
        "max_model_len": 1536,
        "serial": True,
        "verifier": "block",
        "target": "Sprint 4B W4 top64",
        "shares_engine": "lengths",
        "footprint_after_prime": lab.footprint(),
    }
    (path / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (path / "result.jsonl").open("x") as f:
        for item, order, rep in jobs:
            temp, mem = lab.idle_cooling()
            timings = []
            for ordinal, label in enumerate(order):
                row = measure(engine, switch, number, item, label)
                row.update(rep=rep, ordinal=ordinal, block_temp=temp, block_mem=mem)
                print(
                    json.dumps(row, separators=(",", ":"), ensure_ascii=False),
                    file=f,
                    flush=True,
                )
                number += 1
                timings.append(f"{label} {row['generated']}t {row['e2e_ms']:.0f}ms")
            print("Copy", number, item["case"], ", ".join(timings), flush=True)
    print(
        "Copy complete", number - START, "including warmup", lab.footprint(), flush=True
    )


def combined():
    # Hold a reference to the first engine through the follow-up so the host
    # loads the checkpoint and captures the graphs just once.
    original = lab.start
    live = []

    def keep(widths):
        if live or widths != [8, 6, 4]:
            raise RuntimeError("Expected one engine with three captured widths")
        live.extend(original(widths))
        return tuple(live)

    lab.start = keep
    try:
        lab.main()
    finally:
        lab.start = original
    try:
        run(*live)
    finally:
        # A preflight mismatch in a copy kernel must not invalidate the
        # independent chat study. Never continue with a pending request.
        if Path("writing.json").exists() and not live[0].has_unfinished_requests():
            from sampler_trial import run as sampled

            sampled(*live)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    combined()
