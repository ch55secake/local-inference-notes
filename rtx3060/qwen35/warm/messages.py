"""Measure ordinary English replies at a warm loopback vLLM endpoint."""

import argparse
import http.client
import json
import re
import time
from pathlib import Path
from statistics import median

clock = time.perf_counter
HERE = Path(__file__).resolve().parent


def cases():
    prompts = json.loads((HERE / "prompts.json").read_text())
    for section, items in prompts.items():
        for i, item in enumerate(items, 1):
            turns = item if isinstance(item, list) else [item]
            assert len(turns) % 2 == 1
            yield (
                f"{section}-{i}",
                [
                    {"role": "assistant" if j % 2 else "user", "content": msg}
                    for j, msg in enumerate(turns)
                ],
            )


def request(cfg, turns, temp, seed, limit, *, quick=False, params=None, timeout=120):
    body = {
        "model": "bench",
        "messages": turns,
        "temperature": temp,
        "top_p": 1.0,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
    }
    if quick:
        body["vllm_xargs"] = {"rake_quick": 1}
    if params:
        body.update(params)
    headers = {
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
    }
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=timeout)
    raw = json.dumps(body).encode()
    conn.connect()
    chunks = []
    visible_chunks_ms = []
    text = []
    visible = None
    usage = None
    finish = None
    done = False
    seen = 0
    start = clock()
    try:
        conn.request("POST", "/v1/chat/completions", raw, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read(350)))
        for line in response:
            if not line.startswith(b"data:"):
                continue
            dt = round((clock() - start) * 1000, 4)
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            obj = json.loads(line[5:])
            if "error" in obj:
                raise RuntimeError(str(obj["error"])[:400])
            if obj.get("usage"):
                usage = obj["usage"]
                count = usage.get("completion_tokens") or 0
                if count > seen:
                    seen = count
                    chunks.append([dt, count])
            for choice in obj.get("choices", ()):
                segment = choice.get("delta") or {}
                if segment.get("reasoning") or segment.get("reasoning_content"):
                    raise RuntimeError("Reasoning enabled during a non-thinking test")
                delta = segment.get("content") or ""
                if visible is None and delta.strip():
                    visible = dt
                if visible is not None and delta:
                    visible_chunks_ms.append(dt)
                text.append(delta)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
        end = clock()
    finally:
        conn.close()
    assert (
        done
        and usage
        and seen == usage["completion_tokens"]
        and finish
        and visible is not None
    )
    reply = "".join(text)
    assert "<think>" not in reply and "</think>" not in reply
    decode = (
        (chunks[-1][1] - chunks[0][1]) * 1000 / (chunks[-1][0] - chunks[0][0])
        if len(chunks) > 1
        else None
    )
    return {
        "start": start,
        "end": end,
        "temperature": temp,
        "seed": seed,
        "limit": limit,
        "input_tokens": usage["prompt_tokens"],
        "generated": seen,
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish": finish,
        "first_token_ms": chunks[0][0],
        "visible_ms": visible,
        "e2e_ms": round((end - start) * 1000, 4),
        "decode_tps": decode,
        "chunks": chunks,
        "visible_chunks_ms": visible_chunks_ms,
        "words": len(reply.split()),
        "reply": reply,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("run")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--seed", type=int, default=359)
    parser.add_argument("--limit", type=int, default=640)
    opts = parser.parse_args()
    assert all(re.fullmatch("[A-Za-z0-9_-]+", x) for x in (opts.server, opts.run))
    cfg = json.loads((HERE / f"{opts.server}.local").read_text())
    ordered = list(enumerate(cases()))
    out = HERE / f"{opts.run}.jsonl"
    assert not out.exists()
    warmup = [
        {
            "role": "user",
            "content": "Explain how a bicycle bell works in two sentences.",
        }
    ]
    for _ in range(2):
        request(cfg, warmup, opts.temperature, opts.seed - 1, 48)
    with out.open("x") as file:
        batch = []
        for idx, (case, turns) in reversed(ordered) if opts.reverse else ordered:
            r = request(cfg, turns, opts.temperature, opts.seed + idx, opts.limit)
            data = {"case": case, "messages": turns, **r}
            file.write(json.dumps(data, ensure_ascii=False) + "\n")
            file.flush()
            batch.append(r)
            if len(batch) == 6:
                print(
                    opts.run,
                    case.split("-")[0],
                    "sec",
                    round(sum(m["e2e_ms"] for m in batch) / 1000, 3),
                    "visible ms",
                    round(median(m["visible_ms"] for m in batch), 1),
                    "decode",
                    round(median(m["decode_tps"] for m in batch if m["decode_tps"]), 1),
                    "tokens",
                    sum(m["generated"] for m in batch),
                    "stopped",
                    sum(m["finish"] == "stop" for m in batch),
                    flush=True,
                )
                batch = []


if __name__ == "__main__":
    main()
