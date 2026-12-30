"""Paired single-stream vLLM experiment on the 4B AWQ checkpoint.

Keep all GPU work in this process. No port, client requests or concurrent jobs
in the benchmark. The experiment uses an external idle GPU check and an
independent resource scope on a Linux host.
"""

import argparse
import hashlib
import itertools
import json
import os
import resource
import sys
import time
from pathlib import Path

CLOCK = time.perf_counter
WIDTH = 4
SEED = 17
BUDGET = 448
MIB = 1024**2


def unpack(label, default):
    """The legacy labels imply one width. Explicit labels allow mixed lengths."""
    name, marker, steps = label.partition("@")
    if marker and steps not in {"2", "3", "4", "6", "8", "10", "12"}:
        raise ValueError("Unknown draft length")
    return name, int(steps) if marker else default


def settings(choices, available, default):
    variants = [unpack(label, default) for label in choices]
    if (
        not 1 <= len(variants) <= 4
        or len(variants) != len(set(variants))
        or not all(arm in available for arm, _ in variants)
    ):
        raise ValueError("Expected one to four distinct, available settings")
    return sorted({k for _, k in variants}, reverse=True)


def resources(k):
    # Budget the recurrent state for all verification positions. One active
    # sequence. Shorter contexts make room for the larger state at high k.
    if k <= 4:
        return BUDGET, 2048, 0.39
    if k == 6:
        return 552, 2048, 0.403
    if k == 8:
        return 656, 1536, 0.415
    if k == 10:
        return 780, 1536, 0.42
    if k == 12:
        return 900, 1536, 0.42
    raise ValueError("Unexpected verification width")


def choose_width(owner, batch, lookup):
    """Override the next proposal length only for a singleton request."""
    ids = batch.num_scheduled_tokens
    if batch.skip_drafts or not ids:
        return
    if (
        len(ids) != 1
        or owner.num_spec_tokens != lookup[1]
        or owner.dynamic_sd_lookup != lookup
        or batch.num_spec_tokens_to_schedule != lookup[1]
    ):
        raise RuntimeError("Expected one request and the configured vLLM schedule")
    req = owner.requests[next(iter(ids))]
    if req.sampling_params is None:
        raise RuntimeError("Expected generation request")
    args = req.sampling_params.extra_args or {}
    value = args.get("study_width")
    if type(value) is not int or value not in lookup[1:]:
        raise RuntimeError("Missing or unsupported proposal length")
    batch.num_spec_tokens_to_schedule = value


def schedule(widths):
    from functools import wraps
    from inspect import signature

    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._update_after_schedule
    if getattr(original, "_study_width", False) or list(
        signature(original).parameters
    ) != ["self", "scheduler_output"]:
        raise RuntimeError("Unknown scheduler interface or another active hook")
    lookup = [0] + widths

    @wraps(original)
    def update(self, scheduler_output):
        choose_width(self, scheduler_output, lookup)
        return original(self, scheduler_output)

    update._study_width = True
    Scheduler._update_after_schedule = update


def stamp():
    """Read only counters for this process's own transient scope."""
    p = Path("/proc/self")
    grp = (p / "cgroup").read_text().split("0::")[-1].strip().lstrip("/")
    cg = Path("/sys/fs/cgroup") / grp
    out = {
        f"{tag}_us": int(
            (cg / (tag + ".pressure")).read_text().split("total=")[1].splitlines()[0]
        )
        for tag in ("io", "cpu", "memory")
    }
    out["major_faults"] = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    out["swap_bytes"] = int((cg / "memory.swap.current").read_text())
    out["read_bytes"] = int(
        (p / "io").read_text().split("read_bytes: ")[1].splitlines()[0]
    )
    return out


def counters():
    from prometheus_client import REGISTRY

    result = {}
    for collection in REGISTRY.collect():
        for sample in collection.samples:
            if sample.name.startswith("vllm:spec_decode_num_") and sample.name.endswith(
                "_total"
            ):
                pos = sample.labels.get("position")
                name = sample.name.removeprefix("vllm:spec_decode_num_").removesuffix(
                    "_total"
                )
                if pos is not None:
                    name += "_" + str(pos)
                result[name] = sample.value
    return result


def idle_cooling():
    # Temperature from the experiment's own half-second monitor, outside timed spans.
    def reading():
        with Path("samples.gpu").open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 768))
            for line in reversed(f.read().splitlines()):
                cols = line.split(b",")
                if len(cols) == 7:
                    return float(cols[1]), int(cols[4])
        raise ValueError("Missing GPU sample")

    temp, mem = reading()
    if temp < 77:
        return temp, mem
    print("Cooling between pairs", temp, flush=True)
    until = CLOCK() + 135
    while temp > 64:
        if CLOCK() >= until:
            raise RuntimeError("Busy or insufficient cooling")
        time.sleep(3)
        temp, mem = reading()
    return temp, mem


def start(widths):
    import vllm
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    if (
        vllm.__version__.split("+")[0] != "0.36.0"
        or os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0"
    ):
        raise RuntimeError("Requires pinned vLLM in one process")
    k = widths[0]
    budget, context, fraction = resources(k)
    options = {
        "model": str(Path("models/q35-4b").resolve()),
        "max_model_len": context,
        "seed": SEED,
        "tensor_parallel_size": 1,
        "max_num_seqs": len(widths),
        "max_num_batched_tokens": 640,
        "gpu_memory_utilization": 0.43,
        "kv_cache_memory_bytes": budget * MIB,
        "enable_extensible_kv_cache": False,
        "enable_prefix_caching": False,
        "performance_mode": "interactivity",
        "language_model_only": True,
        "reasoning_parser": "qwen3",
        "kernel_config": {"enable_jit_warmup": False},
        "compilation_config": {
            "prefill_cudagraph_capture_token_sizes": [
                16,
                20,
                24,
                32,
                40,
                48,
                56,
                64,
                80,
                96,
                112,
                128,
            ],
            "decode_cudagraph_capture_request_sizes": [1],
        },
        "speculative_config": {
            "method": "mtp",
            "num_speculative_tokens": k,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "draft_temperature_scale": 0.8,
        },
        "release_weight_page_cache": True,
        "disable_log_stats": False,
    }
    import torch
    from rake_swift import bank

    # Leave room for the existing, idle service. A local CUDA OOM must fail
    # this experiment before its allocator can take the full device.
    torch.cuda.set_per_process_memory_fraction(fraction)
    if len(widths) > 1:
        schedule(widths)
        options["speculative_config"]["num_speculative_tokens_per_batch_size"] = [
            (i, i, value) for i, value in enumerate(widths, start=1)
        ]
    engine = LLMEngine.from_engine_args(EngineArgs(**options))

    if bank.ACTIVE is None or engine.has_unfinished_requests():
        raise RuntimeError("Expected one empty in-process engine")
    torch.cuda.synchronize()
    return engine, bank.ACTIVE


def footprint():
    import torch

    free, total = torch.cuda.mem_get_info()
    return {
        "free_mib": int(free // MIB),
        "device_mib": int(total // MIB),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 2),
    }


def render(tokenizer, text):
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer.encode(formatted, add_special_tokens=False)
    if not isinstance(ids, list):
        ids = list(ids.ids if hasattr(ids, "ids") else ids)
    return ids


def measure(engine, bank, number, row, arm, k, emit=None):
    import torch
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    if engine.has_unfinished_requests():
        raise RuntimeError("Concurrent requests unsupported")
    prm = SamplingParams(
        temperature=row["temperature"],
        seed=row["seed"],
        max_tokens=row["cap"],
        top_p=1.0,
        top_k=-1,
        extra_args={"study_width": k},
        output_kind=RequestOutputKind.DELTA,
    )
    tokenizer = engine.get_tokenizer()
    request_id = f"test-{number}"
    seen = []
    chunks = []
    parts = []
    visible = []
    finish = None
    steps = 0
    torch.cuda.synchronize()
    before = counters()
    s0 = stamp()
    epoch = time.time()
    begin = CLOCK()
    ids = render(tokenizer, row["prompt"])
    after_render = CLOCK()
    if len(ids) + row["cap"] > engine.vllm_config.model_config.max_model_len:
        raise ValueError("Prompt too long")
    with torch.inference_mode():
        updated = bank.apply(arm, ids)
    after_bank = CLOCK()
    engine.add_request(request_id, {"prompt_token_ids": ids}, prm)
    while engine.has_unfinished_requests():
        steps += 1
        for delta in engine.step():
            mark = round(1000 * (CLOCK() - begin), 4)
            if delta.request_id != request_id or len(delta.outputs) != 1:
                raise RuntimeError("Expected one request")
            obj = delta.outputs[0]
            if obj.token_ids:
                seen.extend(obj.token_ids)
                chunks.append((mark, len(seen)))
            if obj.text:
                parts.append(obj.text)
                if obj.text.strip():
                    visible.append(mark)
                if emit is not None:
                    emit(obj.text)
            if delta.finished:
                finish = obj.finish_reason
    end = CLOCK()
    s1 = stamp()
    result = {key: value - s0[key] for key, value in s1.items()}
    counts = {key: val - before.get(key, 0) for key, val in counters().items()}
    reply = "".join(parts)
    if (
        not chunks
        or not visible
        or finish not in ("length", "stop")
        or len(seen) > row["cap"]
    ):
        raise RuntimeError(f"Invalid reply {len(seen)} {finish}")
    if counts.get("drafts", 0) and counts.get("draft_tokens") != k * counts.get(
        "drafts"
    ):
        raise RuntimeError("Unexpected proposal count")
    return {
        "number": number,
        "arm": arm,
        "k": k,
        "case": row["case"],
        "group": row["group"],
        "temperature": row["temperature"],
        "seed": row["seed"],
        "cap": row["cap"],
        "epoch": epoch,
        "input_tokens": len(ids),
        "input_hash": hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest(),
        "generated": len(seen),
        "reference_input": row.get("prompt_tokens"),
        "digest": hashlib.sha256(row["prompt"].encode()).hexdigest(),
        "render_ms": round(1000 * (after_render - begin), 4),
        "prepare_ms": round(1000 * (after_bank - after_render), 4),
        "inserted": updated,
        "first_token_ms": chunks[0][0],
        "visible_ms": visible[0],
        "e2e_ms": round((end - begin) * 1000, 4),
        "chunks": chunks,
        "visible_chunks_ms": visible,
        "steps": steps,
        "counts": counts,
        "proc": result,
        "finish": finish,
        "reply": reply,
        "ids": seen,
        "matches_reference": (
            hashlib.sha256(reply.encode()).hexdigest() == row["reference"]
        )
        if "reference" in row
        else None,
    }


def ordering(choices):
    if len(choices) == 4:
        return [
            tuple(choices[i] for i in p)
            for p in ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
        ]
    return list(itertools.permutations(choices))


def plan(deck, groups, choices, repeats=1):
    orders = ordering(choices)
    for name in groups:
        items = [r for r in deck if r["group"] == name]
        if not items:
            raise ValueError(f"Unknown group {name}")
        for rep in range(repeats):
            for index, item in enumerate(items):
                order = orders[(index + rep * max(1, len(orders) // 2)) % len(orders)]
                yield item, order, rep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default="edits,last,functions,stories,chat,checks")
    p.add_argument("--arms")
    p.add_argument("--check-terminal", action="store_true")
    p.add_argument("--repeats", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--width", type=int, choices=(2, 4, 6, 8), default=WIDTH)
    args = p.parse_args()
    initial = CLOCK()
    arms = json.loads(Path("swift/rake_swift/orders.json").read_text())
    available = list(arms) + [a + "+input" for a in arms]
    choices = args.arms.split(",") if args.arms else available
    widths = settings(choices, available, args.width)
    deck = json.loads(Path("prompts.json").read_text())
    jobs = list(plan(deck, args.groups.split(","), choices, args.repeats))
    print("Jobs", len(jobs), "arms", choices, flush=True)
    engine, bank = start(widths)
    ready = CLOCK()
    print("Engine ready", round(ready - initial, 2), "seconds", footprint(), flush=True)
    number = 0
    with Path("prime.jsonl").open("x") as primes:
        for temp, kind in ((0, "edits"), (0.7, "chat")):
            row = dict(
                next(r for r in deck if r["group"] == kind),
                case=f"prime-{kind}",
                cap=48,
                temperature=temp,
            )
            for label in choices:
                arm, k = unpack(label, args.width)
                result = measure(engine, bank, number, row, arm, k)
                print(
                    "Prime",
                    label,
                    temp,
                    result["input_tokens"],
                    result["reference_input"],
                    result["counts"].get("drafts"),
                    result["generated"],
                    flush=True,
                )
                print(
                    json.dumps(result, separators=(",", ":")), file=primes, flush=True
                )
                number += 1
    offset = CLOCK()
    meta = {
        "engine_s": round(ready - initial, 3),
        "prime_s": round(offset - ready, 3),
        "arms": choices,
        "width": args.width,
        "captured_widths": widths,
        "footprint_after_prime": footprint(),
        "max_model_len": resources(widths[0])[1],
        "max_num_seqs": len(widths),
        "allocator_fraction": resources(widths[0])[2],
        "groups": args.groups.split(","),
        "repeats": args.repeats,
        "rows": len(next(iter(arms.values()))),
        "kv_mib": resources(widths[0])[0],
        "serial": True,
        "verifier": "block",
        "draft_temperature_scale": 0.8,
        "seed": SEED,
    }
    Path("experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with Path("result.jsonl").open("x") as f:
        for item, order, rep in jobs:
            temp, mem = idle_cooling()
            timings = []
            for ordinal, label in enumerate(order):
                arm, k = unpack(label, args.width)
                row = measure(engine, bank, number, item, arm, k)
                row.update(rep=rep, ordinal=ordinal, block_temp=temp, block_mem=mem)
                print(
                    json.dumps(row, separators=(",", ":"), ensure_ascii=False),
                    file=f,
                    flush=True,
                )
                number += 1
                timings.append(f"{label} {row['generated']}t {row['e2e_ms']:.0f}ms")
            print("Pair", number, item["case"], ", ".join(timings), flush=True)
    print("Finished", number, "requests including warmup", footprint(), flush=True)
    if args.check_terminal:
        from terminal import check

        check(engine, bank, number)


if __name__ == "__main__":
    if not __debug__ or sys.version_info < (3, 11):
        raise RuntimeError("Require Python 3.11+ and assertions")
    main()
