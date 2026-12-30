"""Stream one message on Rake and report time to first text and throughput."""

import argparse
import http.client
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("run_name")
ap.add_argument("--max-tokens", type=int, default=1536)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--seed", type=int, default=359)
ap.add_argument(
    "--quick",
    action="store_true",
    help="Use relaxed verification for creative text on swift or swift4. Accuracy may fall.",
)
ap.add_argument(
    "--gaps",
    action="store_true",
    help="Show median, p95 and longest pauses between pieces of visible text.",
)
args = ap.parse_args()
if not args.run_name.replace("-", "").replace("_", "").isalnum():
    ap.error("Use a plain run name")
if args.max_tokens < 1 or args.max_tokens >= 4096:
    ap.error("Use a positive output limit below 4096")
if not 0 <= args.temperature <= 2:
    ap.error("Use a temperature from 0 to 2.")
prompt = sys.stdin.read().strip()
if not prompt:
    ap.error("Provide the prompt on standard input")
try:
    cfg = json.loads(Path(__file__).with_name(args.run_name + ".local").read_text())
except FileNotFoundError:
    sys.exit(
        f"{args.run_name} is stopped. Start it in a second shell with "
        f"bash chat9.sh {args.run_name} swift"
    )
if args.quick:
    if cfg.get("profile") not in ("swift", "swift4"):
        ap.error("--quick requires a swift or swift4 server.")
    if args.temperature < 0.01:
        ap.error("--quick is for sampled text. Remove it for greedy generation.")
    print(
        "Quick mode uses relaxed verification. Answers can be less accurate.",
        file=sys.stderr,
    )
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
if args.quick:
    body["vllm_xargs"] = {"rake_quick": 1}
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
        {"Content-Type": "application/json", "Authorization": "Bearer " + cfg["key"]},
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
finally:
    conn.close()
