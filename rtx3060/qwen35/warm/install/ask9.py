"""Stream Qwen replies on Rake and report latency and throughput."""

import argparse
import http.client
import json
import os
import sys
import time
from pathlib import Path

import ready9

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("run_name")
length = ap.add_mutually_exclusive_group()
length.add_argument("--max-tokens", type=int, default=1536)
length.add_argument(
    "--long",
    action="store_true",
    help="Allow up to 3584 output tokens for a short prompt.",
)
ap.add_argument(
    "--write",
    action="store_true",
    help="Use Qwen's general writing settings with a presence penalty.",
)
ap.add_argument(
    "--no-wait", action="store_true", help="Exit if launch or warmup is incomplete."
)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--seed", type=int, default=359)
ap.add_argument(
    "--quick",
    action="store_true",
    help="Use relaxed verification for creative text on swift, swift4 or sprint4. Accuracy may fall.",
)
ap.add_argument(
    "--raw",
    action="store_true",
    help="With --quick, reuse the previous unrestricted sampler. Expect loops and errors.",
)
ap.add_argument(
    "--gaps",
    action="store_true",
    help="Show median, p95 and longest pauses between pieces of visible text.",
)
ap.add_argument(
    "--interactive",
    action="store_true",
    help="Keep the client open. Each nonempty line starts an independent request.",
)
args = ap.parse_args()
if args.raw and (not args.quick or args.write):
    ap.error("--raw requires --quick and cannot be used with --write.")
if args.long:
    args.max_tokens = 3584
if args.write and args.temperature < 0.01:
    ap.error("--write is for sampled generation.")
if not args.run_name.replace("-", "").replace("_", "").isalnum():
    ap.error("Use a plain run name")
if args.max_tokens < 1 or args.max_tokens >= 4096:
    ap.error("Use a positive output limit below 4096")
if not 0 <= args.temperature <= 2:
    ap.error("Use a temperature from 0 to 2.")
if not args.interactive:
    prompt = sys.stdin.read().strip()
    if not prompt:
        ap.error("Provide the prompt on standard input")
try:
    root = Path(__file__).resolve().parent
    endpoint = root / (args.run_name + ".local")
    if (
        endpoint.is_symlink()
        or endpoint.stat().st_uid != os.getuid()
        or endpoint.stat().st_mode & 0o077
    ):
        sys.exit("Expected a private endpoint file owned by this account.")
    cfg = json.loads(endpoint.read_text())
    pid = int((root / (args.run_name + ".pid")).read_text())
except FileNotFoundError:
    sys.exit(
        f"{args.run_name} is stopped. Start it in a second shell with "
        f"bash chat9.sh {args.run_name} sprint4"
    )
if args.quick:
    if cfg.get("profile") not in ready9.PROFILES:
        ap.error("--quick requires swift, swift4 or sprint4.")
    if args.temperature < 0.01:
        ap.error("--quick is for sampled text. Remove it for greedy generation.")
    print(
        "Quick mode uses relaxed verification. Check facts and watch for repetition.",
        file=sys.stderr,
    )
mode = (
    ("draft" if args.write else "quick")
    if args.quick
    else ("write" if args.write else "normal")
)
if args.raw:
    mode = "raw"
    print("Raw sampling can repeat entire paragraphs.", file=sys.stderr)
if mode == "draft" and mode not in cfg.get("paths", ()):
    ap.error("Restart with a current Swift launcher for --quick with --write.")


def check_server():
    if "runtime" in cfg:
        try:
            ready9.wait(root, args.run_name, cfg, pid, 0 if args.no_wait else 900)
        except (ValueError, OSError, RuntimeError) as exc:
            sys.exit(str(exc))
    elif not ready9.matching(root, args.run_name, pid, cfg["port"]):
        sys.exit(f"{args.run_name} has no matching server process.")


def send(prompt):
    entered = time.perf_counter()
    check_server()
    body = {
        "model": "bench",
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": args.temperature,
        "top_p": 1.0,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    body.update(ready9.options(mode, legacy="runtime" not in cfg))
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=180)
    try:
        try:
            conn.connect()
        except ConnectionRefusedError:
            sys.exit(
                f"{args.run_name} is not accepting requests yet. "
                f"Run python3 -SB status9.py {args.run_name} to check."
            )
        start = time.perf_counter()
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body).encode(),
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer " + cfg["key"],
            },
        )
        res = conn.getresponse()
        if res.status != 200:
            sys.exit(f"HTTP {res.status} {res.read(300).decode(errors='replace')}")
        finished = False
        usage = None
        reason = None
        visible = None
        chunks = []
        last_text = None
        gaps = []
        for line in res:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                finished = True
                break
            dt = time.perf_counter() - start
            ev = json.loads(line[5:])
            if "error" in ev:
                sys.exit(str(ev["error"])[:300])
            if ev.get("usage"):
                usage = ev["usage"]
                count = usage.get("completion_tokens", 0) or 0
                if count and (not chunks or count > chunks[-1][1]):
                    chunks.append((dt, count))
            for result in ev.get("choices", []):
                t = (result.get("delta") or {}).get("content")
                if t:
                    if visible is None and t.strip():
                        visible = dt
                    if visible is not None:
                        if last_text is not None:
                            gaps.append(1000 * (dt - last_text))
                        last_text = dt
                    print(t, end="", flush=True)
                if result.get("finish_reason"):
                    reason = result["finish_reason"]
        elapsed = time.perf_counter() - start
        print(flush=True)
        if not finished or not usage or not chunks or visible is None:
            sys.exit("Incomplete stream")
        n = usage["completion_tokens"]
        waiting = start - entered
        if waiting >= 0.025:
            print(
                f"Before request {waiting:.3f} s. Including this wait, {1000 * (waiting + visible):.0f} ms to first text, {elapsed + waiting:.3f} s to finish ({n / (elapsed + waiting):.1f} tokens/s).",
                file=sys.stderr,
            )
        if args.gaps:
            print(
                f"{chunks[0][0] * 1000:.0f} ms to first reported token.",
                file=sys.stderr,
            )
        decode = ""
        if len(chunks) > 1:
            rate = (n - chunks[0][1]) / (chunks[-1][0] - chunks[0][0])
            decode = f"{rate:.1f} tokens/s while streaming, "
        print(
            f"{visible * 1000:.0f} ms to first text, {decode}{n} tokens in {elapsed:.3f} s "
            f"({n / elapsed:.1f} tokens/s including initial delay), finish {reason}",
            file=sys.stderr,
        )
        if args.gaps and gaps:
            gaps.sort()
            print(
                f"Text gaps in ms, median {gaps[(len(gaps) - 1) // 2]:.1f}, "
                f"p95 {gaps[(95 * len(gaps) - 1) // 100]:.1f}, longest {gaps[-1]:.1f}, "
                f"{sum(gap > 100 for gap in gaps)} over 100 ms",
                file=sys.stderr,
            )
        if reason == "length":
            note = (
                " Use --long for up to 3584 tokens on short prompts."
                if args.max_tokens < 3584
                else " The server context holds 4096 tokens including the prompt."
            )
            print(f"Output stopped at the token limit.{note}", file=sys.stderr)
    finally:
        conn.close()


if args.interactive:
    check_server()
    print(
        "Ready for prompts. Each nonempty line starts a separate request. Ctrl-D to exit.",
        file=sys.stderr,
        flush=True,
    )
    try:
        while True:
            if sys.stdin.isatty():
                print("> ", file=sys.stderr, flush=True, end="")
            line = sys.stdin.readline()
            if not line:
                break
            if line.strip():
                send(line.strip())
    except KeyboardInterrupt:
        print(file=sys.stderr)
        sys.exit(130)
else:
    send(prompt)
