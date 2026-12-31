"""Check exact Qwen text IDs and time a serial CPU replay. No model is loaded."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from source_trials import SIZES, cases, collect
from text_blocks import BACKEND, PIECE, Encoder, compatible

LEFT = ("a", "Ω", ".", "'s", "<|im_end|>", " \n", "\t", "e\u0301", "🙂", "!!\r")
RIGHT = ("A", "z", "3", "!", "'", "_", "(x)", "<|im_start|>", "</think>", "e\u0301")


def boundaries():
    for tail in LEFT:
        for head in RIGHT:
            # Put the LF at the first eligible position of each new fixture.
            base = "AΩ 453\t{ x!\n   y } café ❤️ <think> 你好\n" * 410
            payload = base[: PIECE - len(tail) - 1] + tail + "\n" + head + base
            yield payload


def layouts(size, sources):
    for label, phase, text, suffix, *_ in cases(size, sources):
        yield f"{size}-{label}-{phase}", [{"role": "user", "content": text + suffix}]


def timed(fn, value):
    start = perf_counter()
    ids = fn(value)
    return ids, (perf_counter() - start) * 1000


def replay(tokenizer, sources):
    if not compatible(tokenizer):
        raise RuntimeError("Unexpected tokenizer backend")
    cold = Encoder(tokenizer)
    for text in ("word", "x" * 24000, "\n   " * 6000, "你好\n" * 8000):
        if cold.encode(text) is not None:
            raise ValueError("Expected fallback to ordinary tokenization")
    for i, text in enumerate(boundaries(), 1):
        encoded = cold.encode(text)
        if encoded is None:
            raise ValueError(f"Did not exercise the cache at boundary {i}")
        if encoded != tokenizer.encode(text, add_special_tokens=False):
            raise ValueError(f"Mismatch at boundary {i}")
    print(
        json.dumps(
            {"backend": BACKEND, "exact_boundary_tests": i, "fallback_tests": 4}
        ),
        flush=True,
    )
    encoder = Encoder(tokenizer)
    flags = {"enable_thinking": False, "add_generation_prompt": True}

    def full(turns):
        return tokenizer.apply_chat_template(
            turns, tokenize=True, return_dict=False, **flags
        )

    def reuse(turns):
        text = tokenizer.apply_chat_template(turns, tokenize=False, **flags)
        return encoder.encode(text)

    for size in SIZES:
        for j, (case, turns) in enumerate(layouts(size, sources)):
            before = encoder.piece.cache_info()
            if j % 2 == 0:
                ids, first = timed(full, turns)
                cached, second = timed(reuse, turns)
            else:
                cached, second = timed(reuse, turns)
                ids, first = timed(full, turns)
            after = encoder.piece.cache_info()
            if ids != cached:
                raise ValueError(f"Different tokens for {case}")
            print(
                json.dumps(
                    {
                        "case": case,
                        "sha256": sha256(
                            json.dumps(turns, ensure_ascii=False).encode()
                        ).hexdigest(),
                        "tokens": len(ids),
                        "same_ids": True,
                        "whole_ms": first,
                        "cached_ms": second,
                        "hits": after.hits - before.hits,
                        "misses": after.misses - before.misses,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("--source", type=Path)
    opts = p.parse_args()
    from transformers import AutoTokenizer

    replay(
        AutoTokenizer.from_pretrained(opts.tokenizer, local_files_only=True),
        json.loads(opts.source.read_text()) if opts.source else collect(),
    )
