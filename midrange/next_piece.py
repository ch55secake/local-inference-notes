"""Read one new token per diagnostic request on the already loaded local project."""

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import sys
from pathlib import Path

import begin_tokens
import quiet

SALT = "opening-fresh-65536-0"
SEED = 731


def post(cfg, path, body):
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=120)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(body).encode(),
            {
                "Authorization": "Bearer " + cfg["key"],
                "Content-Type": "application/json",
            },
        )
        res = conn.getresponse()
        data = json.loads(res.read())
        if res.status != 200:
            raise RuntimeError(f"Local probe rejected with HTTP {res.status}")
        return data
    finally:
        conn.close()


def plan(i):
    return ("name", "paren") if i % 2 == 0 else ("paren", "name")


def fingerprint(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("part", choices=("choice", "split"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or not all(
        os.environ.get(x) == "1" for x in ("RAKE_WAIT_FOR_BUILD", "RAKE_COOL_GAPS")
    ):
        parser.error("Use a private local endpoint with both host checks enabled")
    root = Path.cwd()
    sys.path.insert(0, str(root))
    import dialog
    import target

    cfg = json.loads((root / (args.name + ".local")).read_text())
    if cfg.get("profile") != "sprint4" or cfg.get("source_drafts") is not True:
        raise ValueError("Needs the measured Sprint4 edit service")
    tok = Tokenizer.from_file("models/q35-4b/tokenizer.json")
    folder = root / "samples"
    base = (folder / "project-65536.txt").read_text() + "\n\n"
    cases = json.loads((folder / "fresh.json").read_text())
    cases = list(enumerate(cases))
    random.Random(265144).shuffle(cases)
    for i, task in cases:
        name = task["source"].split("(", 1)[0].rstrip()
        current = task["source"] + "\n\n" + task["instruction"] + begin_tokens.SUFFIX
        turns, tail = target.arrange(base, current, "separate")
        suffix = dialog.suffix_length(cfg, tail)
        if not suffix:
            raise ValueError("Question length unavailable")
        body = {
            "model": "bench",
            "temperature": 0,
            "max_tokens": 1,
            "seed": SEED,
            "top_p": 1.0,
            "cache_salt": SALT,
            "stream": False,
            "return_token_ids": True,
            "vllm_xargs": {
                "rake_steps": 7,
                "rake_suffix": suffix,
                "rake_proposal": "source",
            },
        }

        def encode(text):
            return tok.encode(text, add_special_tokens=False).ids

        def decode(ids):
            return tok.decode(ids, skip_special_tokens=False)

        prompt = "".join(
            "<|im_start|>user\n" + x["content"].strip() + "<|im_end|>\n" for x in turns
        )
        prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n" + name
        ids = encode(prompt)
        paren = encode("(")
        if len(paren) != 1 or ids + paren != encode(prompt + "("):
            raise ValueError("Unexpected token boundary")
        source = encode(prompt[: -len(name)] + task["source"])
        next_id = source[len(ids)]
        piece = decode([next_id])
        if source[: len(ids)] != ids or not piece.startswith("(") or len(piece) < 2:
            raise ValueError("No spanning source token")
        splits = paren + encode(piece[1:])
        if decode(splits) != piece:
            raise ValueError("Non-equivalent tokenizations")
        for variant in plan(i):
            case = task["id"] + "-" + variant
            quiet.before(case, root / "holds.log")
            if args.part == "choice":
                extra = [] if variant == "name" else paren
                assistant = name if not extra else name + "("
                spec = {
                    **body,
                    "messages": turns + [{"role": "assistant", "content": assistant}],
                    "chat_template_kwargs": {
                        "enable_thinking": False,
                        "rake_cache_text": True,
                    },
                    "continue_final_message": True,
                    "add_generation_prompt": False,
                    "echo": False,
                }
                result = post(cfg, "/v1/chat/completions", spec)
                choice = result["choices"][0]
                prompt_ids = result.get("prompt_token_ids")
            else:
                extra = [next_id] if variant == "name" else splits
                result = post(
                    cfg,
                    "/v1/completions",
                    {**body, "prompt": ids + extra, "add_special_tokens": False},
                )
                choice = result["choices"][0]
                prompt_ids = choice.get("prompt_token_ids") or result.get(
                    "prompt_token_ids"
                )
            out = choice["token_ids"]
            if prompt_ids != ids + extra or len(out) != 1:
                raise ValueError((case, len(ids), len(prompt_ids or []), len(out)))
            stat = result["usage"]
            detail = stat.get("prompt_tokens_details") or {}
            row = {
                "case": task["id"],
                "part": args.part,
                "variant": variant,
                "base": fingerprint(ids),
                "text": hashlib.sha256(decode(prompt_ids).encode()).hexdigest(),
                "input": len(prompt_ids),
                "reused": detail.get("cached_tokens"),
                "extra": extra,
                "output": out[0],
                "piece": decode(out),
                "finish": choice["finish_reason"],
            }
            print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
