"""Send a prompt on stdin to a running benchmark profile on this Linux host."""

import argparse
import http.client
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("run_name")
ap.add_argument("--max-tokens", type=int, default=384)
args = ap.parse_args()
if not args.run_name.replace("-", "").replace("_", "").isalnum():
    ap.error("Use a plain run name")
if args.max_tokens < 1 or args.max_tokens >= 4096:
    ap.error("Use a positive output limit below 4096")
prompt = sys.stdin.read().strip()
if not prompt:
    ap.error("Provide the prompt on standard input")
cfg = json.loads(Path(__file__).with_name(args.run_name + ".local").read_text())
body = {
    "model": "bench",
    "messages": [{"role": "user", "content": prompt}],
    "chat_template_kwargs": {"enable_thinking": False},
    "temperature": 0,
    "max_tokens": args.max_tokens,
    "stream": True,
    "stream_options": {"include_usage": True},
}
conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=180)
try:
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
    for line in res:
        if not line.startswith(b"data:"):
            continue
        if line[5:].strip() == b"[DONE]":
            finished = True
            break
        ev = json.loads(line[5:])
        if "error" in ev:
            sys.exit(str(ev["error"])[:300])
        if ev.get("usage"):
            usage = ev["usage"]
        for result in ev.get("choices", []):
            t = (result.get("delta") or {}).get("content")
            if t:
                print(t, end="", flush=True)
            if result.get("finish_reason"):
                reason = result["finish_reason"]
    elapsed = time.perf_counter() - start
    print(flush=True)
    if not finished or not usage:
        sys.exit("Incomplete stream")
    n = usage["completion_tokens"]
    print(
        f"{n} generated tokens in {elapsed:.3f} s ({n / elapsed:.1f} tok/s including initial delay), finish {reason}",
        file=sys.stderr,
    )
finally:
    conn.close()
