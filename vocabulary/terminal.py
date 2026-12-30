"""A one-request-at-a-time console for the pinned in-process Qwen experiment."""

import argparse
import io
import json
import os
import re
import sys
import time
from itertools import pairwise
from pathlib import Path

import engine as lab

SUFFIX = (
    " Return the entire edited Python function exactly, including its signature and any comments."
    " Keep all other text, blank lines and indentation unchanged. No code fences or prose."
)
HELP = """Enter one message per line. Each request is independent.
:code QUESTION      Generate code at temperature zero.
:edit INSTRUCTION   Paste one function on the following lines. End with :end.
:cancel             Discard the function being entered.
:quit               Release the GPU and exit.
"""
UNSAFE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


class InputError(ValueError):
    pass


def message(text, instruction=None):
    if not text.strip():
        raise InputError("Empty prompt.")
    if instruction is None:
        return text.strip()
    if not instruction.strip():
        raise InputError("Supply a change to make.")
    return text.strip("\r\n") + "\n\n" + instruction.strip() + SUFFIX


def delivery(t, out):
    out.write(UNSAFE.sub("", t))
    out.flush()


def request(
    engine,
    bank,
    number,
    out,
    mode,
    text,
    instruction=None,
    length=1024,
    width=8,
    seed=17,
    proposal="english",
    lookup=None,
):
    start = time.perf_counter()
    if mode not in {"chat", "code", "edit"} or (mode == "edit") != (
        instruction is not None
    ):
        raise InputError("Use chat, code or edit with a valid instruction.")
    if proposal not in bank.options or width not in {4, 6, 8}:
        raise InputError("Unsupported draft settings.")
    prompt = message(text, instruction)
    k = width if mode == "edit" else 4
    arm = proposal + ("+input" if mode == "edit" else "")
    limit = engine.vllm_config.model_config.max_model_len
    if len(prompt) > 16 * limit:
        raise InputError("Shorten the input to fit the context.")
    ids = lab.render(engine.get_tokenizer(), prompt)
    cap = min(length, limit - len(ids) - k - 1)
    if cap < 1:
        raise InputError(f"Input leaves no generation room in {limit} tokens.")
    row = {
        "prompt": prompt,
        "temperature": 0.7 if mode == "chat" else 0.0,
        "case": "terminal",
        "group": mode,
        "cap": cap,
        "seed": seed,
    }
    first = None

    def emit(t):
        nonlocal first
        delivery(t, out)
        if first is None and t.strip():
            first = (time.perf_counter() - start) * 1000

    if mode == "edit" and lookup is not None:
        if width != 8 or cap < 2:
            raise InputError(
                "Copy needs eight proposals and room for two output tokens."
            )
        switch, policy = lookup
        with switch.choose(policy, k, row["temperature"]):
            result = lab.measure(engine, switch, number, row, policy, k, emit)
    else:
        result = lab.measure(engine, bank, number, row, arm, k, emit)
    result["terminal_ms"] = (time.perf_counter() - start) * 1000
    result["terminal_first_ms"] = first
    return result


def timing(r):
    gaps = [b - a for a, b in pairwise(r["visible_chunks_ms"])]
    return (
        f"{r['terminal_first_ms']:.0f} ms to first text, {r['generated']} tokens in "
        f"{r['terminal_ms'] / 1000:.3f} s, "
        f"{r['generated'] * 1000 / r['terminal_ms']:.1f} tok/s overall, "
        f"longest text gap {max(gaps, default=0):.1f} ms, "
        f"{r['arm']} with {r['k']} drafts, finish {r['finish']}"
    )


def check(engine, bank, start):
    """Exercise the input, streaming and reporting code on public test prompts."""
    from hashlib import sha256

    source = "def size(n=8):\n    return n"
    instruction = "Change the default value of n from 8 to 12."
    plan = [
        ("chat", "Name one fruit. Use one word.", None, 4),
        ("edit", source, instruction, 6),
        ("edit", source, instruction, 8),
        ("code", "Write a one-line Python assignment that sets count to 12.", None, 4),
        ("chat", "Name one fruit. Use one word.", None, 4),
    ]
    proposal = next(iter(bank.options))
    checks = []
    for i, (mode, text, hint, width) in enumerate(plan, start):
        out = io.StringIO()
        r = request(engine, bank, i, out, mode, text, hint, 64, width, 17, proposal)
        assert r["reply"] == out.getvalue() and r["k"] == width
        assert r["input_tokens"] == len(
            lab.render(engine.get_tokenizer(), message(text, hint))
        )
        assert r["digest"] == sha256(message(text, hint).encode()).hexdigest()
        assert r["terminal_first_ms"] <= r["terminal_ms"]
        checks.append(
            {
                "mode": mode,
                "reply": r["reply"],
                "width": width,
                "inserted": r["inserted"],
                "report": timing(r),
            }
        )
    assert checks[0]["reply"] == checks[-1]["reply"]
    with Path("terminal.json").open("x") as f:
        json.dump(checks, f, indent=2)
        print(file=f)
    print("Terminal check complete", len(checks), flush=True)


def prompts(source, interactive):
    if not interactive:
        yield "chat", source.read(), None
        return
    print(HELP, file=sys.stderr, flush=True)
    while True:
        print("> ", end="", file=sys.stderr, flush=True)
        line = source.readline()
        if not line or line.strip() == ":quit":
            return
        if not line.strip():
            continue
        if line.strip() == ":help":
            print(HELP, file=sys.stderr)
            continue
        if line.startswith(":edit "):
            print(
                "Paste a function. End with :end or discard with :cancel.",
                file=sys.stderr,
            )
            body = []
            for part in source:
                if part.strip() == ":cancel":
                    break
                if part.strip() == ":end":
                    yield "edit", "".join(body), line[len(":edit ") :].strip()
                    break
                body.append(part)
            else:
                print("Incomplete input discarded.", file=sys.stderr)
                return
        elif line.startswith(":code "):
            yield "code", line[len(":code ") :], None
        elif line.startswith(":"):
            print(HELP, file=sys.stderr)
        else:
            yield "chat", line, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--edit", metavar="CHANGE")
    mode.add_argument("--code", action="store_true")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument(
        "--drafts",
        type=int,
        choices=[4, 6, 8],
        default=8,
        help="Proposals per edit round",
    )
    p.add_argument(
        "--copy",
        choices=("weighted", "native"),
        help="Copy proposals for edits only. Requires eight drafts.",
    )
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if not 1 <= args.max_tokens <= 1535 or not 0 <= args.seed <= 2**31 - 1:
        p.error("Invalid length or seed.")
    interact = args.interactive or (
        sys.stdin.isatty() and not args.code and args.edit is None
    )
    if args.copy:
        if not interact and args.edit is None:
            p.error("Use --copy with --edit or --interactive.")
        if args.drafts != 8 or args.max_tokens < 2:
            p.error("Copy requires --drafts 8 and at least two output tokens.")
        from selector import Select

    if not interact:
        body = sys.stdin.read()
        try:
            message(body, args.edit)
        except InputError as e:
            p.error(str(e))
        kind = "edit" if args.edit is not None else "code" if args.code else "chat"
        jobs = [(kind, body, args.edit)]
    else:
        jobs = prompts(sys.stdin, True)
    # Keep vLLM diagnostics out of the stream, even for a shell pipeline.
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    begun = time.perf_counter()
    engine, bank = lab.start([8, 6, 4])
    proposal = next(iter(bank.options))
    if len(bank.options) != 1:
        raise ValueError("Only one base vocabulary may be selected for the terminal")
    lookup = (Select(engine, bank), args.copy) if args.copy else None
    for n, k in enumerate((4, 6, 8)):
        if k == 4:
            request(
                engine,
                bank,
                n,
                io.StringIO(),
                "chat",
                "Give one word for a calm lake.",
                length=16,
                proposal=proposal,
            )
        else:
            request(
                engine,
                bank,
                n,
                io.StringIO(),
                "edit",
                "def size(n=8):\n    return n",
                "Change 8 to 12.",
                32,
                k,
                17,
                proposal,
                lookup if k == 8 else None,
            )
    print(
        f"Ready in {time.perf_counter() - begun:.1f} s. Independent requests, "
        "normal block verification, approximate Sprint target.",
        file=sys.stderr,
    )
    for j, (mode_, text, hint) in enumerate(jobs, 3):
        try:
            r = request(
                engine,
                bank,
                j,
                out,
                mode_,
                text,
                hint,
                args.max_tokens,
                args.drafts,
                args.seed,
                proposal,
                lookup,
            )
        except InputError as exc:
            if not interact:
                p.error(str(exc))
            print(str(exc), file=sys.stderr)
            continue
        if not r["reply"].endswith("\n"):
            out.write("\n")
            out.flush()
        print(timing(r), file=sys.stderr, flush=True)
        if r["finish"] == "length":
            print(
                "Reply reached its token limit and may be incomplete.", file=sys.stderr
            )
        del r
    out.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
