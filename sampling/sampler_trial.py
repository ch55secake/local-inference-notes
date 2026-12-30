"""Tune only the proposal temperature. Keep the target at 0.7 and width at 4."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import engine as lab

SCALES = {"stock": 0.80, "cool": 0.50, "mid": 0.65, "same": 1.00}
FIRST = 20000
SEED_DELTA = 100003


def panel(known, fresh):
    fields = ("group", "case", "prompt", "seed", "cap", "temperature")
    items = [
        {k: r[k] for k in fields} for r in known if r["group"] in ("chat", "checks")
    ]
    for r in items:
        if r["group"] == "chat":
            r.update(group="pilot", cap=1024)
    for i, (kind, prompt) in enumerate(fresh, 1):
        if kind not in ("essay", "explain", "message", "plan", "code", "creative"):
            raise ValueError("Unexpected task")
        items.append(
            {
                "case": f"fresh-{i:02d}-{kind}",
                "group": "writing",
                "prompt": prompt,
                "seed": 301227 + i,
                "temperature": 0.7,
                "cap": 1024,
            }
        )
    assert len(items) == len({r["prompt"] for r in items}) == 84
    assert not {r["prompt"] for r in items if r["group"] == "writing"}.intersection(
        r["prompt"] for r in known
    )
    assert all(r["temperature"] == 0.7 for r in items)
    return items


def candidate(pilot):
    stats = defaultdict(lambda: [0, 0])
    for r in pilot:
        assert r["group"] == "pilot"
        acc = stats[r["scale_name"]]
        acc[0] += r["generated"] - 1
        acc[1] += int(r["counts"]["drafts"])
    assert set(stats) == set(SCALES)
    return max(
        (x for x in SCALES if x != "stock"),
        key=lambda x: (stats[x][0] / stats[x][1], -abs(SCALES[x] - 0.8)),
    )


def plan(items, chosen=None):
    if chosen is None:
        yield from lab.plan(items, ["pilot"], list(SCALES))
    else:
        if chosen not in SCALES or chosen == "stock":
            raise ValueError("Unexpected candidate")
        for row, order, rep in lab.plan(
            items, ["writing", "checks"], ["stock", chosen], 2
        ):
            yield dict(row, seed=row["seed"] + rep * SEED_DELTA), order, rep


def calibrate(engine, bank, number, item, label):
    if engine.has_unfinished_requests() or item["temperature"] != 0.7:
        raise RuntimeError("This study requires one independent sampled request")
    runner = engine.model_executor.driver_worker.worker.model_runner
    if (
        not runner.rejection_sampler.use_block_verification
        or runner.rejection_sampler.fly_window_size
    ):
        raise RuntimeError("Expected normal block sampling")
    state = runner.sampler.sampling_states
    if (
        state.draft_temperature is state.temperature
        or state.draft_temperature_scale != 0.8
        or "add_request" in vars(state)
        or "propose" in vars(runner.speculator)
    ):
        raise RuntimeError("Unexpected draft state")
    original = state.add_request
    saved = state.draft_temperature_scale
    values = []

    def capture(*args, **kw):
        status = original(*args, **kw)
        idx = args[0] if args else kw["req_idx"]
        values.append(
            [float(state.temperature.np[idx]), float(state.draft_temperature.np[idx])]
        )
        return status

    try:
        state.draft_temperature_scale = SCALES[label]
        state.add_request = capture
        r = lab.measure(engine, bank, number, item, "english", 4)
    finally:
        state.draft_temperature_scale = saved
        del state.add_request
    assert len(values) == 1 and abs(values[0][0] - 0.7) < 1e-6
    assert abs(values[0][1] - 0.7 * SCALES[label]) < 1e-6
    return dict(r, scale_name=label, scale=SCALES[label], temperatures=values[0])


def run(engine, bank):
    folder = Path("sampling")
    folder.mkdir(mode=0o700)
    deck = panel(
        json.loads(Path("prompts.json").read_text()),
        json.loads(Path("writing.json").read_text()),
    )
    assert len(bank.options) == 1 and "english" in bank.options
    print("Starting sampled requests", len(deck), flush=True)
    number = FIRST
    test = dict(
        next(row for row in deck if row["group"] == "pilot"), case="prime-scale", cap=64
    )
    with (folder / "prime.jsonl").open("x") as f:
        for label in SCALES:
            r = calibrate(engine, bank, number, test, label)
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            number += 1
    pilot = []
    chosen = None
    with (folder / "result.jsonl").open("x") as f:
        for phase in ("pilot", "confirmation"):
            for item, order, rep in plan(deck, chosen):
                temp, mem = lab.idle_cooling()
                timings = []
                for ordinal, label in enumerate(order):
                    r = calibrate(engine, bank, number, item, label)
                    r.update(rep=rep, ordinal=ordinal, block_temp=temp, block_mem=mem)
                    print(
                        json.dumps(r, separators=(",", ":"), ensure_ascii=False),
                        file=f,
                        flush=True,
                    )
                    if phase == "pilot":
                        pilot.append(r)
                    number += 1
                    timings.append(f"{label} {r['generated']}t {r['e2e_ms']:.0f}ms")
                print("Sample", number, item["case"], ", ".join(timings), flush=True)
            if phase == "pilot":
                chosen = candidate(pilot)
                meta = {
                    "candidate": chosen,
                    "scales": SCALES,
                    "width": 4,
                    "temperature": 0.7,
                    "pilot_requests": len(pilot),
                    "pilot_hash": hashlib.sha256(
                        (folder / "result.jsonl").read_bytes()
                    ).hexdigest(),
                    "confirmation_seed_delta": SEED_DELTA,
                    "verifier": "block",
                    "shares_engine": "lengths",
                }
                (folder / "experiment.json").write_text(
                    json.dumps(meta, indent=2) + "\n"
                )
                print("Comparison", chosen, "versus stock", flush=True)
    print(
        "Sampling complete",
        number - FIRST,
        "including warmup",
        lab.footprint(),
        flush=True,
    )
