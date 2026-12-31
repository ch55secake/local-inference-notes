"""Compare the two vLLM render paths down to every prompt token on the CPU."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace


def examples():
    """Prepare the measured inputs on a CPU checkout with no weights."""
    import results as r

    for n in r.SIZES:
        rows = r.by_size(r.load(r.DATA / "recent", "main"), n)
        text, keys = r.recover(4187, n, rows[0]["lines"], rows[0]["sha256"])
        for key, prompt, suffix, *_ in r.workload.plan(text, keys):
            yield "main", f"{n}-{key}", r.messages(prompt + suffix)
    first = r.load(r.DATA / "recent", "edits")[0]
    text, _ = r.recover(r.edits.TRIAL, r.edits.SIZE, first["lines"], first["sha256"])
    for pos, doc, tail, *_ in r.edits.revisions(text):
        yield "edits", str(pos), r.messages(doc + tail)
    docs = {}
    for row, (key, tag) in zip(
        r.load(r.DATA / "recent", "rotation"), r.rotation.ORDER, strict=True
    ):
        n, trial = r.rotation.FILES[key]
        if tag == "willow":
            docs[key] = r.recover(trial, n, row["lines"], row["sha256"])[0]
        yield "rotation", f"{key}-{tag}", r.messages(docs[key] + r.question(tag))
    sources = r.source_trials.collect()
    for n in r.SIZES:
        for key, phase, doc, suffix, *_ in r.source_trials.cases(n, sources):
            yield "source", f"{n}-{key}-{phase}", r.messages(doc + suffix)
    for n in r.choice.EDIT_SIZES:
        for key, turns, _, _, _, _, _, width in r.choice.edits(n, sources):
            if width == 6:
                yield "functions", f"{n}-{key}", turns
    for task, turns, _, _ in r.input_stats.input_trial.schedule():
        if task["leg"] == 0:
            yield "inputs", task["case"], turns


def digest(turns):
    return sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()


def evaluate(path):
    import text_blocks
    from vllm.renderers import hf
    from vllm.renderers.params import TokenizeParams
    from vllm.tokenizers import get_tokenizer

    tokenizer = get_tokenizer(str(path), truncation_side="left")
    if not text_blocks.compatible(tokenizer):
        raise ValueError("Unexpected backend")
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5"),
        tokenizer_revision=None,
        code_revision=None,
        tokenizer=tokenizer.name_or_path,
        model=tokenizer.name_or_path,
        trust_remote_code=False,
    )
    original = hf.safe_apply_chat_template
    opts = {
        "add_generation_prompt": True,
        "continue_final_message": False,
        "enable_thinking": False,
        "return_dict": False,
    }

    def fallback(*args, **kwargs):
        raise ValueError("Unexpected fallback in a measured case")

    opts["tokenize"] = False
    params = TokenizeParams(
        max_total_tokens=131072, max_output_tokens=1536, add_special_tokens=False
    )
    cached = text_blocks.wrap(original)
    encode = text_blocks.reuse(fallback, hf.BaseRenderer._build_tokens_prompt)
    for line in sys.stdin:
        group, key, turns = json.loads(line)
        messages = [
            {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
            for m in turns
        ]
        text = cached(config, tokenizer, messages, **opts, rake_cache_text=True)
        result = encode(tokenizer, {"prompt": text}, params)
        plain = original(config, tokenizer, messages, **opts)
        control = hf.tokenize_prompt(tokenizer, {"prompt": plain}, params)
        ids = control["prompt_token_ids"]
        if control != result or type(result["prompt"]) is not str:
            raise ValueError((group, key))
        print(
            json.dumps(
                {
                    "group": group,
                    "case": key,
                    "sha256": digest(turns),
                    "tokens": len(ids),
                    "exact": True,
                    "ids": sha256(json.dumps(ids).encode()).hexdigest(),
                }
            ),
            flush=True,
        )


def check(path):
    import results as r

    rows = list(map(json.loads, path.read_text().splitlines()))
    expected = {}
    for group in ("main", "edits", "rotation", "source", "functions"):
        for row in r.load(r.DATA / "recent", group):
            expected[row["sha256"]] = row["input_tokens"]
    if (r.DATA / "memo/inputs.trace").exists():
        for row in r.load(r.DATA / "memo", "inputs"):
            expected[row["sha256"]] = row["input_tokens"]
    counts = {}
    checked = {}
    for row, (group, key, turns) in zip(rows, examples(), strict=True):
        code = digest(turns)
        count = row["tokens"]
        r.require(
            row["group"] == group
            and row["case"] == key
            and row["sha256"] == code
            and row["exact"] is True
            and len(row["ids"]) == 64
            and count > 30000
            and count == expected.get(code, count),
            key,
        )
        r.require(checked.setdefault(code, row["ids"]) == row["ids"], key)
        counts.setdefault(group, []).append(count)
    for group, lengths in counts.items():
        yield {
            "suite": group,
            "exact": len(lengths),
            "tokens": sum(lengths),
            "minimum": min(lengths),
            "maximum": max(lengths),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path)
    opts = p.parse_args()
    if opts.tokenizer:
        evaluate(opts.tokenizer)
    else:
        for row in examples():
            print(json.dumps(row, ensure_ascii=False))
