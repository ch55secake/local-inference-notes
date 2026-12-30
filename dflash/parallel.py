"""Projection costs for a parallel DFlash draft with the original AWQ verifier."""

import argparse
import json
import os
from pathlib import Path

import engine as lab
import fetch
import layers
import original

GROUPS = ("writing", "new-code", "functions", "new-edits", "checks")
BUDGETS = {4: 496, 6: 640, 7: 720, 8: 784}
DELTA = 100003


def plan(deck):
    for group in GROUPS:
        branch = "output+input" if group == "new-edits" else "output"
        for item, arms, rep in lab.plan(deck, [group], ["full", branch], 2):
            seed = item["seed"] + rep * DELTA if item["temperature"] else item["seed"]
            yield dict(item, seed=seed), arms, rep


def settings(path, k):
    opts, _, _ = original.options(8)
    opts.update(
        {
            "max_num_seqs": 1,
            "seed": 17,
            "kv_cache_memory_bytes": BUDGETS[k] * lab.MIB,
            "trust_remote_code": False,
            "speculative_config": {
                "method": "dflash",
                "model": str(path),
                "quantization": "compressed-tensors",
                "num_speculative_tokens": k,
                "draft_sample_method": "probabilistic",
                "rejection_sample_method": "block",
                "draft_temperature_scale": 0.8,
            },
        }
    )
    return opts


def start(path, k):
    import torch
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    if (
        not __debug__
        or vllm.__version__.split("+")[0] != "0.36.0"
        or os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"
        or os.environ.get("VLLM_PLUGINS") != ""
        or "RAKE_PROFILE" in os.environ
    ):
        raise RuntimeError("Expected a single process with plugins disabled")
    torch.cuda.set_per_process_memory_fraction(0.415)
    with layers.install(path) as active:
        engine = LLMEngine.from_engine_args(EngineArgs(**settings(path, k)))
    (projection,) = active
    runner = engine.model_executor.driver_worker.worker.model_runner
    if (
        runner.speculator is not projection.drafter
        or runner.speculator.draft_logits is None
        or not runner.rejection_sampler.use_block_verification
        or runner.rejection_sampler.fly_window_size
        or engine.has_unfinished_requests()
    ):
        raise RuntimeError("Inconsistent drafter or verifier")
    torch.cuda.synchronize()
    return engine, projection, original.output_info(runner)


def measure(engine, bank, number, item, arm, k):
    before = bank.calls.tolist()
    row = lab.measure(engine, bank, number, item, arm, k)
    now = bank.calls.tolist()
    counts = [a - b for a, b in zip(now, before, strict=True)]
    use = int(arm != "full")
    if counts[1 - use] or not counts[use]:
        raise RuntimeError(f"Unexpected GPU projection use {arm} {counts}")
    row["projection_calls"] = counts
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, choices=tuple(BUDGETS), default=7)
    p.add_argument("--draft", type=Path, required=True)
    args = p.parse_args()
    path = args.draft.resolve()
    k = args.width
    header = fetch.verify(path)
    deck = json.loads(Path("prompts.json").read_text())
    jobs = list(plan(deck))
    assert len(jobs) == 204 and len(deck) == 102
    initial = lab.CLOCK()
    print("Verified parallel draft", header, "sets", len(jobs), flush=True)
    engine, projection, head = start(path, k)
    ready = lab.CLOCK()
    print(
        "Engine ready",
        round(ready - initial, 2),
        "s",
        lab.footprint(),
        head,
        flush=True,
    )
    number = 0
    with Path("prime.jsonl").open("x") as f:
        for group in ("functions", "checks"):
            row = dict(
                next(r for r in deck if r["group"] == group),
                case="prime-" + group,
                cap=48,
            )
            for arm in ("full", "output", "output+input"):
                result = measure(engine, projection, number, row, arm, k)
                print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
                print(
                    "Prime",
                    group,
                    arm,
                    result["projection_calls"],
                    result["generated"],
                    flush=True,
                )
                number += 1
    meta = {
        "engine_s": round(ready - initial, 3),
        "prime_s": round(lab.CLOCK() - ready, 3),
        "width": k,
        "groups": GROUPS,
        "repeats": 2,
        "serial": True,
        "max_model_len": 1536,
        "verifier": "block",
        "draft_temperature_scale": 0.8,
        "output": head,
        "drafter": fetch.REPO,
        "revision": fetch.REVISION,
        "tensors": header,
        "kv_mib": BUDGETS[k],
        "footprint_after_prime": lab.footprint(),
    }
    Path("experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with Path("result.jsonl").open("x") as f:
        for item, order, rep in jobs:
            temp, mem = lab.idle_cooling()
            timings = []
            for ordinal, arm in enumerate(order):
                r = measure(engine, projection, number, item, arm, k)
                r.update(rep=rep, ordinal=ordinal, block_temp=temp, block_mem=mem)
                print(
                    json.dumps(r, separators=(",", ":"), ensure_ascii=False),
                    file=f,
                    flush=True,
                )
                number += 1
                timings.append(f"{arm} {r['generated']}t {r['e2e_ms']:.0f}ms")
            print("Pair", number, item["case"], ", ".join(timings), flush=True)
    print("Finished", number, "requests including warmup", lab.footprint(), flush=True)


if __name__ == "__main__":
    main()
