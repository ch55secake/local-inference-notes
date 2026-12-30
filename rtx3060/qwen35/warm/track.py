"""One isolated request and attributable Linux and engine counters."""

import argparse
import json
import os
import time
from pathlib import Path

from messages import request
from prefill import query_http
from sample import counters


def read_config(name):
    cfg = json.loads(Path(name + ".local").read_text())
    pid = int(Path(name + ".pid").read_text())
    root = Path("/proc") / str(pid)
    group = Path("/sys/fs/cgroup") / (root / "cgroup").read_text().split("0::")[
        -1
    ].strip().lstrip("/")
    engines = [
        int(p)
        for p in (group / "cgroup.procs").read_text().split()
        if Path("/proc", p, "comm").read_text().startswith("VLLM::Engine")
    ]
    if len(engines) != 1:
        raise ValueError("Expected one engine")
    return cfg, pid, engines[0], group


def snapshot(pid, engine, group):
    result = {}
    for name, p in (("api", pid), ("engine", engine)):
        proc = Path("/proc") / str(p)
        raw = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        result[name + "_majflt"] = int(raw[9])
        result[name + "_read_bytes"] = int(
            (proc / "io").read_text().split("read_bytes: ")[1].splitlines()[0]
        )
        result[name + "_cpu_ms"] = (
            (int(raw[11]) + int(raw[12])) * 1000 / os.sysconf("SC_CLK_TCK")
        )
    for name in ("io", "memory", "cpu"):
        result[name + "_stall_us"] = int(
            (group / (name + ".pressure"))
            .read_text()
            .split("total=")[1]
            .splitlines()[0]
        )
    result["high_events"] = int(
        (group / "memory.events").read_text().split("high ")[1].splitlines()[0]
    )
    result["swap_bytes"] = int((group / "memory.swap.current").read_text())
    return result


def take(server, tag, text, temp=0.7, seed=359, limit=1536, quick=False, params=None):
    cfg, pid, engine, group = server
    start_at = time.time()
    backend = counters(cfg)
    if active(cfg):
        raise RuntimeError("Other users active")
    start = snapshot(pid, engine, group)
    turns = [{"role": "user", "content": text}]
    settings = {"quick": quick}
    if params:
        settings["params"] = params
    x = request(cfg, turns, temp, seed, limit, **settings)
    after = snapshot(pid, engine, group)
    delta = {k: after[k] - v for k, v in start.items()}
    counts = {k: v - backend[k] for k, v in counters(cfg).items()}
    isolated = counts["request_prefill_time_seconds_count"] == 1
    result = dict(
        tag=tag,
        epoch=start_at,
        quick=quick,
        params=params,
        prompt=text,
        counts=counts,
        proc=delta,
        isolated=isolated,
        **x,
    )
    print(
        tag,
        x["finish"],
        x["generated"],
        "tokens",
        round(x["visible_ms"], 1),
        "ms first",
        round(counts["request_prefill_time_seconds_sum"] * 1000, 1),
        "prefill",
        round(x["e2e_ms"], 1),
        "ms total",
        round(x["decode_tps"] or 0, 1),
        "t/s",
        delta["api_majflt"],
        delta["engine_majflt"],
        "majflt",
        round(delta["io_stall_us"] / 1000, 1),
        "ms I/O",
        isolated,
        flush=True,
    )
    return result


def active(cfg):
    lines = query_http(cfg, "/metrics").splitlines()
    return sum(
        float(line.split()[-1])
        for line in lines
        if line.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("outfile")
    parser.add_argument("flags")
    parser.add_argument("--tokens", type=int, default=96)
    p = parser.parse_args()
    host = read_config(p.name)
    with Path(p.outfile).open("x") as out:
        for i, setting in enumerate(p.flags):
            r = take(
                host,
                f"{setting}{i}",
                "Write me a short essay about cheese",
                quick=setting == "q",
                limit=p.tokens,
            )
            print(json.dumps(r), file=out, flush=True)
            if not r["isolated"]:
                break
