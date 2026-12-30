"""Return one edited function using prompt lookup and the AWQ checkpoint's tied head."""

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

import engine
import terminal

LANGUAGES = ("Python", "Go", "JavaScript")
EXAMPLE = "def size(n=8):\n    return n"
CHANGE = "Change the default value of n from 8 to 12."


def prompt(text, change, language):
    if language not in LANGUAGES or not change or not change.strip():
        raise terminal.InputError("Specify the language and a nonempty change.")
    p = terminal.message(text, change)
    assert p.endswith(terminal.SUFFIX)
    return p.removesuffix(terminal.SUFFIX) + terminal.SUFFIX.replace("Python", language)


def request(model, switch, number, out, text, change, language, policy, limit):
    start = time.perf_counter()
    if policy not in ("native", "weighted") or switch.name is not None:
        raise ValueError("Expected an idle GPU lookup engine.")
    k = switch.maximum
    message = prompt(text, change, language)
    context = model.vllm_config.model_config.max_model_len
    if len(message) > 16 * context:
        raise terminal.InputError("Shorten the input.")
    ids = engine.render(model.get_tokenizer(), message)
    cap = min(limit, context - len(ids) - k - 1)
    if cap < 2:
        raise terminal.InputError("The function leaves too little room for an edit.")
    row = {
        "prompt": message,
        "temperature": 0,
        "cap": cap,
        "seed": 17,
        "group": "editor",
        "case": "terminal",
    }
    visible = None

    def emit(t):
        nonlocal visible
        terminal.delivery(t, out)
        if t.strip() and visible is None:
            visible = time.perf_counter()

    result = switch.measure(model, number, row, (policy, k), emit=emit)
    if visible is None or result["input_tokens"] != len(ids):
        raise RuntimeError("The model returned no visible text or the input changed.")
    result["terminal_first_ms"] = (visible - start) * 1000
    result["terminal_ms"] = (time.perf_counter() - start) * 1000
    return result


def check(model, switch, start):
    # These fixtures are excluded from all measured panels.
    tasks = [
        (EXAMPLE, CHANGE, "Python", "native"),
        (
            "func size() int {\n\treturn 8\n}",
            "Return 12 instead of 8.",
            "Go",
            "weighted",
        ),
        (
            "function size(){\n return 8;\n}",
            "Return 12 instead of 8.",
            "JavaScript",
            "native",
        ),
        (EXAMPLE, CHANGE, "Python", "weighted"),
    ]
    outputs = []
    for n, (text, change, lang, policy) in enumerate(tasks, start):
        sink = io.StringIO()
        r = request(model, switch, n, sink, text, change, lang, policy, 96)
        assert r["reply"] == sink.getvalue()
        assert r["arm"] == policy and r["k"] == switch.maximum
        assert not model.has_unfinished_requests() and switch.name is None
        outputs.append(
            {
                "language": lang,
                "policy": policy,
                "k": r["k"],
                "reply": r["reply"],
                "streamed": True,
                "finish": r["finish"],
                "report": terminal.timing(r),
            }
        )
    with Path("editor.json").open("x") as dst:
        json.dump(outputs, dst, indent=2)
        print(file=dst)
    print("Editor check complete", len(outputs), flush=True)


def jobs(source):
    print(
        "Enter a change on one line. Paste a function, then :end on a line by itself. Use :cancel to discard or :quit to leave.",
        file=sys.stderr,
    )
    while True:
        print("Change > ", end="", file=sys.stderr, flush=True)
        change = source.readline()
        if not change or change.strip() == ":quit":
            return
        if not change.strip():
            continue
        parts = []
        print("Function > ", end="", file=sys.stderr, flush=True)
        for line in source:
            code = line.strip()
            if code == ":end":
                yield "".join(parts), change.strip()
                break
            if code == ":cancel":
                break
            if code == ":quit":
                return
            parts.append(line)
        else:
            print("Discarded incomplete input.", file=sys.stderr)
            return


def main():
    import original

    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interactive", action="store_true")
    mode.add_argument("--edit", metavar="CHANGE")
    p.add_argument("--language", choices=LANGUAGES, default="Python")
    p.add_argument("--copy", choices=["native", "weighted"], default="native")
    p.add_argument("--max-tokens", type=int, default=768)
    args = p.parse_args()
    if not 2 <= args.max_tokens < original.MAX_LEN:
        p.error("Choose an output limit of at least 2 and smaller than the context.")
    if args.interactive:
        todo = jobs(sys.stdin)
    else:
        text = sys.stdin.read()
        try:
            prompt(text, args.edit, args.language)
        except terminal.InputError as exc:
            p.error(str(exc))
        todo = [(text, args.edit)]
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    start = time.perf_counter()
    width = int(Path(__file__).with_name("width.txt").read_text())
    if width not in original.RESOURCES:
        raise ValueError("Unsupported graph size")
    model, switch = original.start(width)
    request(model, switch, 0, io.StringIO(), EXAMPLE, CHANGE, "Python", args.copy, 64)
    print(
        f"Ready in {time.perf_counter() - start:.1f} s. {args.language}, {args.copy} lookup, {width} proposals, original AWQ output head.",
        file=sys.stderr,
        flush=True,
    )
    for n, (body, change) in enumerate(todo, 1):
        try:
            r = request(
                model,
                switch,
                n,
                out,
                body,
                change,
                args.language,
                args.copy,
                args.max_tokens,
            )
        except terminal.InputError as exc:
            if not args.interactive:
                p.error(str(exc))
            print(str(exc), file=sys.stderr)
            continue
        if not r["reply"].endswith("\n"):
            out.write("\n")
            out.flush()
        print(terminal.timing(r), file=sys.stderr, flush=True)
        if r["finish"] != "stop":
            print(
                "Incomplete output. Review the original and the proposed change.",
                file=sys.stderr,
            )
            if not args.interactive:
                raise SystemExit(3)
        del r
    out.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
