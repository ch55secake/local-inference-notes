"""Separate in-process control with the checkpoint's original, tied output weights.

One request at a time on vLLM 0.36.0. Prompt lookup changes the proposals.
It never changes the model's weights or the target's greedy decision rule.
"""

import argparse
import json
import os
import sys
from copy import copy
from pathlib import Path

import engine as lab

GROUPS = ("unseen", "new-edits")
REPEATS = 2
BASELINE = "single"
MAX_LEN = 1536
RESOURCES = {8: (656, 0.402), 12: (900, 0.412), 15: (1080, 0.415)}


def arms(maximum):
    options = [
        ("single", 0),
        ("weighted", 8),
        ("native", maximum),
        ("weighted", maximum),
    ]
    return list(dict.fromkeys(options))


def options(maximum):
    widths = sorted({k for _, k in arms(maximum)}, reverse=True)
    budget, fraction = RESOURCES[maximum]
    return (
        {
            "model": str(Path("models/q35-4b").resolve()),
            "max_model_len": MAX_LEN,
            "seed": 17,
            "tensor_parallel_size": 1,
            "max_num_seqs": len(widths),
            "max_num_batched_tokens": 640,
            "gpu_memory_utilization": 0.43,
            "kv_cache_memory_bytes": budget * lab.MIB,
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
                "method": "ngram_gpu",
                "num_speculative_tokens": maximum,
                "num_speculative_tokens_per_batch_size": [
                    (i, i, k) for i, k in enumerate(widths, 1)
                ],
                "prompt_lookup_min": 1,
                "prompt_lookup_max": 5,
                "draft_sample_method": "greedy",
                "rejection_sample_method": "standard",
            },
            "release_weight_page_cache": True,
            "disable_log_stats": False,
        },
        widths,
        fraction,
    )


def output_info(runner):
    model = runner.model
    language = (
        model.get_language_model() if hasattr(model, "get_language_model") else model
    )
    head = language.lm_head
    weight = head.weight
    embed = language.model.embed_tokens.weight
    if (
        weight.data_ptr() != embed.data_ptr()
        or head is not language.model.embed_tokens
        or language.logits_processor.org_vocab_size != 248320
        or list(weight.shape) != [248320, 2560]
        or weight.element_size() != 2
        or weight.device.type != "cuda"
        or any(name.split(".")[0] == "rake_swift" for name in sys.modules)
        or not type(head).__module__.startswith("vllm.")
    ):
        raise RuntimeError("Expected the checkpoint's original tied GPU weights")
    return {
        "model": type(model).__name__,
        "head": type(head).__name__,
        "tied": True,
        "dtype": str(weight.dtype),
        "shape": list(weight.shape),
        "bytes": weight.numel() * weight.element_size(),
    }


class Switch:
    def __init__(self, engine, maximum):
        from rake_align import AlignedSpeculator
        from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator

        runner = engine.model_executor.driver_worker.worker.model_runner
        self.info = output_info(runner)
        native = runner.speculator
        if (
            not isinstance(native, NgramGPUSpeculator)
            or native.min_n != 1
            or native.max_n != 5
            or native.num_speculative_steps != maximum
            or runner.rejection_sampler.fly_window_size
            or runner.rejection_sampler.use_block_verification
        ):
            raise RuntimeError("Unexpected GPU ngram or verification configuration")
        self.native = native
        self.original = native.propose
        self.aligned = copy(native)
        self.aligned.max_n = 12
        self.aligned.allow_gaps = False
        self.weighted = AlignedSpeculator.propose
        self.maximum = maximum
        self.name = None
        self.width = None
        self.used = []
        native.propose = self.propose

    def apply(self, name, prompt):
        if name != self.name or not prompt:
            raise ValueError("Unexpected request")
        return 0

    def propose(self, batch, *args, **kw):
        actual = kw.get("num_speculative_tokens")
        if batch.num_reqs != 1 or actual not in (0, self.width, self.maximum):
            raise RuntimeError("Bad draft width")
        self.used.append(actual)
        if self.name == BASELINE:
            # The runner masks all trailing positions when K=0. It can still
            # visit the proposal hook for scheduling or chunked input.
            return self.native.drafts[: batch.num_reqs].fill_(-1)
        if self.name == "native":
            return self.original(batch, *args, **kw)
        if self.name == "weighted":
            return self.weighted(self.aligned, batch, *args, **kw)
        raise ValueError("Missing draft policy")

    def measure(self, engine, number, item, setting):
        if item["temperature"] != 0 or setting not in arms(self.maximum):
            raise ValueError("This control is greedy")
        self.name, self.width = setting
        self.used.clear()
        try:
            row = lab.measure(engine, self, number, item, *setting)
            row["proposer_widths"] = {
                str(k): self.used.count(k) for k in sorted(set(self.used))
            }
            if self.width == 0:
                if (
                    row["counts"].get("draft_tokens", 0)
                    or len(row["chunks"]) != row["generated"]
                ):
                    raise RuntimeError("No-draft control produced a block")
            elif self.width not in self.used or not row["counts"].get("drafts"):
                raise RuntimeError("The GPU hook did not make proposals")
            return row
        finally:
            self.name = self.width = None


def start(maximum):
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
        raise RuntimeError("Requires plugin-free single-process vLLM 0.36.0")
    kwargs, widths, fraction = options(maximum)
    torch.cuda.set_per_process_memory_fraction(fraction)
    lab.schedule(widths)
    engine = LLMEngine.from_engine_args(EngineArgs(**kwargs))
    switch = Switch(engine, maximum)
    torch.cuda.synchronize()
    return engine, switch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width", type=int, choices=tuple(RESOURCES), default=15)
    args = p.parse_args()
    initial = lab.CLOCK()
    maximum = args.width
    choices = arms(maximum)
    deck = json.loads(Path("prompts.json").read_text())
    jobs = list(lab.plan(deck, GROUPS, choices, REPEATS))
    assert len(jobs) == 96
    print("Original checkpoint, choices", choices, len(jobs), "sets", flush=True)
    engine, switch = start(maximum)
    ready = lab.CLOCK()
    print(
        "Engine ready",
        round(ready - initial, 3),
        "s",
        lab.footprint(),
        switch.info,
        flush=True,
    )
    prime = dict(
        next(r for r in deck if r["group"] == "edits"), case="prime-original", cap=64
    )
    number = 0
    with Path("prime.jsonl").open("x") as f:
        for setting in choices:
            row = switch.measure(engine, number, prime, setting)
            print(
                "Prime",
                setting,
                row["generated"],
                row["counts"].get("drafts"),
                row["proposer_widths"],
                flush=True,
            )
            print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
            number += 1
    meta = {
        "engine_s": round(ready - initial, 3),
        "prime_s": round(lab.CLOCK() - ready, 3),
        "arms": choices,
        "max_width": maximum,
        "max_model_len": MAX_LEN,
        "groups": GROUPS,
        "repeats": REPEATS,
        "footprint_after_prime": lab.footprint(),
        "kv_mib": RESOURCES[maximum][0],
        "allocator_fraction": RESOURCES[maximum][1],
        "output": switch.info,
        "serial": True,
        "verifier": "standard",
        "method": "ngram_gpu",
    }
    Path("experiment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with Path("result.jsonl").open("x") as fp:
        for item, order, rep in jobs:
            temp, mem = lab.idle_cooling()
            timings = []
            for ordinal, setting in enumerate(order):
                row = switch.measure(engine, number, item, setting)
                row.update(rep=rep, ordinal=ordinal, block_temp=temp, block_mem=mem)
                print(
                    json.dumps(row, separators=(",", ":"), ensure_ascii=False),
                    file=fp,
                    flush=True,
                )
                number += 1
                timings.append(
                    f"{setting[0]}@{setting[1]} {row['generated']}t {row['e2e_ms']:.0f}ms"
                )
            print("Pair", number, item["case"], ", ".join(timings), flush=True)
    print("Finished", number, "requests including warmup", lab.footprint(), flush=True)


if __name__ == "__main__":
    main()
