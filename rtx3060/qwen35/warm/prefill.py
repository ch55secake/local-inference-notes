"""Match one isolated vLLM prefill observation to each streaming request."""

import argparse
import http.client
import json
import re
from pathlib import Path
from statistics import median

from messages import cases, request


def query_http(cfg, url, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=30)
    headers = {
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
    }
    try:
        conn.request(
            "GET" if body is None else "POST",
            url,
            None if body is None else json.dumps(body).encode(),
            headers,
        )
        resp = conn.getresponse()
        buf = resp.read().decode()
        if resp.status != 200:
            raise RuntimeError((resp.status, buf[:200]))
        return buf
    finally:
        conn.close()


def snapshot(cfg):
    wanted = {
        "request_prefill_time_seconds_count",
        "request_prefill_time_seconds_sum",
        "request_queue_time_seconds_sum",
        "request_prefill_kv_computed_tokens_sum",
        "request_prompt_tokens_sum",
        "time_to_first_token_seconds_sum",
    }
    metrics = {}
    for line in query_http(cfg, "/metrics").splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{", 1)[0].split(" ", 1)[0]
        if name in wanted:
            assert name not in metrics
            metrics[name] = float(line.split()[-1])
    assert wanted == metrics.keys(), wanted - metrics.keys()
    return metrics


def measure(cfg, case, turns, seed, limit, trial, target=None):
    before = snapshot(cfg)
    data = request(cfg, turns, 0.7, seed, limit)
    after = snapshot(cfg)
    delta = {k: after[k] - v for k, v in before.items()}
    assert delta["request_prefill_time_seconds_count"] == 1, delta
    assert delta["request_prompt_tokens_sum"] == data["input_tokens"], delta
    assert delta["request_prefill_kv_computed_tokens_sum"] == data["input_tokens"], (
        delta
    )
    if target is not None:
        assert target == data["input_tokens"]
    return dict(
        case=case,
        trial=trial,
        prefill_ms=delta["request_prefill_time_seconds_sum"] * 1000,
        queue_ms=delta["request_queue_time_seconds_sum"] * 1000,
        engine_ttft_ms=delta["time_to_first_token_seconds_sum"] * 1000,
        before=before,
        after=after,
        **data,
    )


def sized(cfg, size):
    def count(turns):
        return json.loads(
            query_http(
                cfg,
                "/tokenize",
                {
                    "model": "bench",
                    "messages": turns,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        )["count"]

    def messages(content):
        return [{"role": "user", "content": content}]

    start = "Summarise these workshop notes in one line.\n"
    phrase = " We reviewed the planned changes and assigned tasks for next week."
    # Token counts at the newline boundary can differ from later repetitions.
    lo, hi = 0, size
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if count(messages(start + phrase * mid)) <= size:
            lo = mid
        else:
            hi = mid
    text = start + phrase * lo
    spare = size - count(messages(text))
    assert 0 <= spare <= 40, spare
    turns = messages(text + " ok" * spare)
    assert count(turns) == size
    return turns


def progress_metric(rows, key):
    # An entire eight-token reply can arrive in one stream event. Its
    # prefill is measured normally but it has no inter-event decode rate.
    values = [r[key] for r in rows if r[key] is not None]
    return round(median(values), 3) if values else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("server")
    ap.add_argument("output", type=Path)
    ap.add_argument("--mode", choices=["chat", "lengths"], default="chat")
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    assert re.fullmatch("[a-zA-Z0-9_-]+", args.server)
    cfg = json.loads(Path(args.server + ".local").read_text())
    for _ in range(2):
        request(
            cfg,
            [
                {
                    "role": "user",
                    "content": "Explain how a bicycle bell works in two sentences.",
                }
            ],
            0.7,
            358,
            48,
        )
    snapshot(cfg)
    tasks = []
    if args.mode == "chat":
        tasks = [
            (case, turns, 359 + i, 1536, 1, None)
            for i, (case, turns) in enumerate(cases())
        ]
    else:
        lens = [64, 128, 256, 512, 1024, 2048, 3072, 4000]
        turns = {n: sized(cfg, n) for n in lens}
        for n in lens:
            request(cfg, turns[n], 0.7, 358, 8)
        for i in range(args.rounds):
            shift = 3 * i % len(lens)
            for n in lens[shift:] + lens[:shift]:
                tasks.append((str(n), turns[n], 359 + i, 8, i + 1, n))
    with args.output.open("x") as f:
        rows = []
        for task in tasks:
            row = measure(cfg, *task)
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
            if len(rows) % 8 == 0:
                print(
                    args.mode,
                    len(rows),
                    *[
                        progress_metric(rows, k)
                        for k in (
                            "prefill_ms",
                            "queue_ms",
                            "first_token_ms",
                            "decode_tps",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    main()
