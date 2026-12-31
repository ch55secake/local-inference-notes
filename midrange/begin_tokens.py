"""Check both renderings on the installed tokenizer, without loading any weights."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import begin_trial

SUFFIX = (
    " Return the entire edited Python function exactly, including its signature and any comments."
    " Keep all other text, blank lines and indentation unchanged. No code fences or prose."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name-only", action="store_true")
    parser.add_argument("--check-blocks", action="store_true")
    args = parser.parse_args()
    if args.check_blocks and not args.name_only:
        parser.error("The extra check is for name continuations")
    from vllm.renderers import hf
    from vllm.tokenizers import get_tokenizer

    path = Path("models/q35-4b").resolve()
    tokenizer = get_tokenizer(str(path), truncation_side="left")
    config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3_5"),
        tokenizer_revision=None,
        code_revision=None,
        tokenizer=tokenizer.name_or_path,
        model=tokenizer.name_or_path,
        trust_remote_code=False,
    )

    def render(turns, continued):
        return hf.safe_apply_chat_template(
            config,
            tokenizer,
            [
                {"role": role, "content": [{"type": "text", "text": text}]}
                for role, text in turns
            ],
            add_generation_prompt=not continued,
            continue_final_message=continued,
            enable_thinking=False,
            return_dict=False,
            tokenize=False,
        )

    if args.check_blocks:
        import name_prefill
        import text_blocks

        if not text_blocks.compatible(tokenizer):
            raise ValueError("Unexpected tokenizer")
        eligible = name_prefill.extend(text_blocks.eligible)
        encoder = text_blocks.Encoder(tokenizer)
    samples = Path("samples")
    for panel, name in (("pilot", "changes"), ("fresh", "fresh")):
        cases = json.loads((samples / (name + ".json")).read_text())
        for size in begin_trial.SIZES:
            base = (samples / f"project-{size}.txt").read_text() + "\n\n"
            for case in [begin_trial.OPEN, *cases]:
                request = case["source"] + "\n\n" + case["instruction"] + SUFFIX
                prefix = case["source"].split("(", 1)[0] + "("
                if args.name_only:
                    prefix = prefix[:-1].rstrip()
                turns = [("user", base), ("user", request)]
                control = render(turns, False)
                candidate = render(turns + [("assistant", prefix)], True)
                if candidate != control + prefix:
                    raise ValueError((case["id"], control[-72:], candidate[-72:]))
                a, b = [
                    tokenizer.encode(s, add_special_tokens=False)
                    for s in (control, candidate)
                ]
                extra = {}
                if args.check_blocks:
                    opts = {
                        "add_generation_prompt": False,
                        "continue_final_message": True,
                        "enable_thinking": False,
                        "return_dict": False,
                        "tokenize": False,
                    }
                    entries = [
                        {"role": role, "content": [{"type": "text", "text": value}]}
                        for role, value in turns + [("assistant", prefix)]
                    ]
                    if text_blocks.eligible(entries, opts) or not eligible(
                        entries, opts
                    ):
                        raise ValueError("Unexpected eligibility")
                    previous = encoder.piece.cache_info()
                    if encoder.encode(candidate) != b:
                        raise ValueError("Different candidate token IDs")
                    info = encoder.piece.cache_info()
                    extra = {
                        "cached": info.hits - previous.hits,
                        "new": info.misses - previous.misses,
                        "positions": len(b),
                        "tokens_sha256": hashlib.sha256(
                            json.dumps(b).encode()
                        ).hexdigest(),
                    }
                shared = next(
                    (i for i, (left, right) in enumerate(zip(a, b)) if left != right),
                    min(len(a), len(b)),
                )
                print(
                    json.dumps(
                        {
                            **extra,
                            "panel": panel,
                            "size": size,
                            "case": case["id"],
                            "free": len(a),
                            "begun": len(b),
                            "shared": shared,
                            "prefix": prefix,
                            "hash": hashlib.sha256(
                                (base + request).encode()
                            ).hexdigest(),
                            "rendered": hashlib.sha256(control.encode()).hexdigest(),
                        },
                        separators=(",", ":"),
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
