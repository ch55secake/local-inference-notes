"""Run isolated, normal-verification requests on a private, warm Rake endpoint."""

import argparse
import hashlib
import itertools
import json
import random
import re
import sys
import time
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
QWEN = HERE.parent / "rtx3060/qwen35"
sys.path.extend(str(QWEN / name) for name in ("warm", "stride"))

from messages import request
from prefill import query_http, snapshot
from sample import counters
from tasks import check, tests
from track import active, read_config
from track import snapshot as proc


def messages(text):
    return [{"role": "user", "content": text}]


def count(cfg, text):
    body = {
        "model": "bench",
        "messages": messages(text),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    return json.loads(query_http(cfg, "/tokenize", body))["count"]


def daily():
    for folder, file, group, seed in [
        ("warm", "heldout.json", "final", 92910),
        ("stride", "cases.json", "hold", 903170),
    ]:
        source = QWEN / folder / file
        if not source.is_file():
            source = HERE / file
        for i, (kind, text) in enumerate(json.loads(source.read_text())):
            yield f"{group}-{kind}-{i + 1}", text, seed + i, 1536, 0.7, None


def logs(tag, lines):
    rng = random.Random(tag)
    services = [
        "inbox",
        "reviews",
        "search",
        "build",
        "router",
        "frontend",
        "payments",
        "shipping",
        "reports",
        "upload",
    ]
    regions = [
        "Dublin",
        "Madrid",
        "Paris",
        "Milan",
        "Berlin",
        "Oslo",
        "London",
        "Zurich",
    ]
    for i in range(lines):
        yield (
            f"Job {i + 1:05d} completed in {rng.randrange(30, 980)} ms. "
            f"Worker {rng.choice(services)} ran in {rng.choice(regions)} "
            f"and returned status {rng.choice([200, 200, 201, 204, 304, 429, 503])}.\n"
        )


def source(tag, lines):
    prefix = f"Incident archive {tag}. Use the following deployment records to answer the question after the logs.\n"
    rows = list(logs(tag, lines))
    flags = ["amber", "willow", "harbour"]
    rng = random.Random(tag + "-markers")
    keys = {flag: str(rng.randrange(100000, 1000000)) for flag in flags}
    for flag, pct in zip(flags, [5, 50, 95]):
        rows[lines * pct // 100] += (
            f"Release label {flag} has the six-digit ticket number {keys[flag]}.\n"
        )
    return prefix + "".join(rows), keys


def question(flag):
    return f"\nWhat is the ticket number for the {flag} release? Return only the six digits."


def document(cfg, n, trial):
    """Make an exactly sized chat prompt. Suffix questions use the same archive."""
    tag = f"R{trial}-{n}"
    lines = max(3, (n - 128) // 34)
    for _ in range(8):
        text, keys = source(tag, lines)
        left = n - count(cfg, text + question("willow"))
        if 2 <= left < 54:
            break
        lines = max(3, lines + ((left - 2) * lines // (n - left)))
    else:
        raise ValueError(f"Cannot fit {n} tokens")
    left -= count(cfg, text + " ok" * left + question("willow")) - n
    text += " ok" * left
    if count(cfg, text + question("willow")) != n:
        raise ValueError("Filler changed tokenization")
    return text, keys, lines


def run_one(server, case, turns, seed, limit, temp, expected, drafts, **metadata):
    cfg, pid, engine, group = server
    if active(cfg):
        raise RuntimeError("Another client is active.")
    before = {**counters(cfg), **snapshot(cfg)}
    before_proc = proc(pid, engine, group)
    epoch = time.time()
    params = {"vllm_xargs": {"rake_steps": drafts}}
    if metadata.get("salt"):
        params["cache_salt"] = metadata["salt"]
    if metadata.get("tail_tokens"):
        params["vllm_xargs"]["rake_suffix"] = metadata["tail_tokens"]
    if metadata.get("hint"):
        params["vllm_xargs"]["rake_document"] = metadata["hint"]
    data = request(cfg, turns, temp, seed, limit, params=params, timeout=900)
    system = {k: v - before_proc[k] for k, v in proc(pid, engine, group).items()}
    after = {**counters(cfg), **snapshot(cfg)}
    ct = {k: round(after[k] - v, 9) for k, v in before.items()}
    used = data["input_tokens"]
    cached = int(used - ct["request_prefill_kv_computed_tokens_sum"])
    if (
        ct["request_prompt_tokens_sum"] != used
        or ct["request_prefill_time_seconds_count"] != 1
    ):
        raise RuntimeError(f"Overlapping request or incorrect usage for {case}")
    if not 0 <= cached < used or data["cached"] not in (None, cached):
        raise ValueError((cached, data["cached"]))
    if ct["verified_tokens"] != ct["draft_tokens"]:
        raise ValueError("Every proposal must be verified")
    visible = data["visible_chunks_ms"]
    gap = max((b - a for a, b in itertools.pairwise(visible)), default=0)
    ok = (
        None
        if expected is None
        else data["finish"] == "stop" and check(data["reply"], expected)
    )
    query = json.dumps(turns, ensure_ascii=False).encode()
    row = dict(
        case=case,
        epoch=epoch,
        sha256=hashlib.sha256(query).hexdigest(),
        reused=cached,
        prefill_ms=1000 * ct["request_prefill_time_seconds_sum"],
        max_gap_ms=round(gap, 4),
        drafts=drafts,
        counts=ct,
        proc=system,
        expected=expected,
        correct=ok,
        **metadata,
        **data,
    )
    print(
        case,
        used,
        "reuse",
        cached,
        f"prefill {row['prefill_ms']:.1f}",
        f"visible {row['visible_ms']:.1f}",
        f"total {row['e2e_ms']:.1f}",
        data["generated"],
        f"decode {data['decode_tps'] or 0:.1f}",
        "gap",
        round(gap, 1),
        ok,
        flush=True,
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("output", type=Path)
    p.add_argument(
        "suite", choices=["daily", "audit", "archive", "dialog", "prime", "essay"]
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[3072, 8192, 16384, 32768])
    p.add_argument("--note-limit", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drafts", type=int, nargs="+", default=[4])
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if not 1 <= args.note_limit <= 4096 or not set(args.drafts).issubset(
        {2, 3, 4, 6, 8}
    ):
        p.error("Invalid output cap or draft width")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name):
        p.error("Bad server name")
    server = read_config(args.name)
    rows = []
    with args.output.open("x") as out:

        def emit(case, turns, seed, cap, temp, target, drafts=4, **extra):
            r = run_one(server, case, turns, seed, cap, temp, target, drafts, **extra)
            print(
                json.dumps(r, separators=(",", ":"), ensure_ascii=False),
                file=out,
                flush=True,
            )
            rows.append(r)
            return r["reply"]

        if args.suite in ("archive", "dialog"):
            for n in args.sizes:
                text, keys, lines = document(server[0], n, args.seed)
                meta = {"size": n, "trial": args.seed, "lines": lines}
                turns = []
                for flag in ("willow", "amber", "harbour"):
                    if not turns or args.suite == "archive":
                        turns = messages(text + question(flag))
                    else:
                        turns.extend(messages(question(flag).strip()))
                    reply = emit(f"{n}-{flag}", turns, 751, 24, 0, keys[flag], **meta)
                    turns.append({"role": "assistant", "content": reply})
                if args.suite == "archive":
                    for k in args.drafts:
                        prompt = text + (
                            "\nWrite a 250-word note for the engineering team about how to "
                            "improve these deployment logs. Give concrete examples."
                        )
                        emit(
                            f"{n}-note-{k}",
                            messages(prompt),
                            359,
                            args.note_limit,
                            0.7,
                            None,
                            k,
                            **meta,
                        )
        else:
            deck = list(daily())
            if args.suite == "audit":
                deck = [
                    (f"{label}-{i}", text, 44201 + i, 96, 0.7, target)
                    for i, (label, text, target) in enumerate(tests())
                ]
            elif args.suite == "prime":
                deck = [
                    (
                        str(i),
                        "Describe an early train journey in two paragraphs.",
                        359,
                        48,
                        0.7,
                        None,
                    )
                    for i in range(2)
                ]
            elif args.suite == "essay":
                deck = [
                    (food, "Write me a short essay about " + food, 359, 1536, 0.7, None)
                    for food in ("cheese", "chocolate", "spices", "maps")
                ]
            if args.reverse:
                deck.reverse()
            for case, text, seed, cap, temp, target in deck:
                for k in args.drafts:
                    emit(
                        case,
                        messages(text),
                        seed + args.seed,
                        cap,
                        temp,
                        target,
                        k,
                        trial=args.seed,
                    )
    print(
        "requests",
        len(rows),
        "tokens",
        sum(r["generated"] for r in rows),
        "t/s",
        round(
            1000 * sum(r["generated"] for r in rows) / sum(r["e2e_ms"] for r in rows), 2
        ),
        "median first",
        round(median(r["visible_ms"] for r in rows), 1),
        "max gap",
        max(r["max_gap_ms"] for r in rows),
    )


if __name__ == "__main__":
    main()
