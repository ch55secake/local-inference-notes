"""Compare first visible text before and after a bounded, measured idle interval.

Use only on a personal vLLM server with no other clients. Each treatment holds
already-used clean library pages in this foreground process. On exit all
helper mappings disappear. No server configuration or process is changed.
"""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

from messages import request
from pages import MIB, Hold, available, identity, mapped, total
from sample import counters
from track import active, read_config, snapshot

SHORT = "Write a short essay about why snow is quiet."
LONG = (
    "Make the function use a timeout of 25 seconds instead of 20. Return the entire edited Python function, with no code fences or prose.\n\n"
    'def describe(items, timeout=20):\n    """Summarize the items for a reader."""\n    result = []\n'
    + "".join(f'    result.append(items.get("field_{i}", None))\n' for i in range(14))
    + "    return result"
)
HERE = Path(__file__).resolve().parent


def plus(a, b):
    result = {k: set(v) for k, v in a.items()}
    for k, values in b.items():
        result.setdefault(k, set()).update(values)
    return result


def delta(after, before):
    return {k: v - before.get(k, 0) for k, v in after.items()}


def system():
    result = {"available_mib": available() // MIB}
    for k in ("io", "cpu", "memory"):
        row = Path("/proc/pressure", k).read_text().splitlines()[0]
        result[k + "_us"] = int(row.split("total=")[1])
        result[k + "_avg10"] = float(row.split("avg10=")[1].split()[0])
    return result


def only_engine(engine):
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=30,
    )
    if listing.split() != [str(engine)]:
        raise RuntimeError("A separate experiment is using the GPU")
    if available() < 2 * 1024 * MIB:
        raise RuntimeError("Host memory pressure")


def prompt(cfg, text, temperature, limit, k):
    return request(
        cfg,
        [{"role": "user", "content": text}],
        temperature,
        35821,
        limit,
        params={"vllm_xargs": {"rake_steps": k}},
    )


def calibration(server, wide):
    cfg, api, engine, group = server
    entered = snapshot(api, engine, group)
    if active(cfg):
        raise RuntimeError("The server is busy")
    before = counters(cfg)
    plan = {}
    result, proc = [], []
    ready = snapshot(api, engine, group)
    for text, temp, k in (
        [(SHORT, 0.7, 4), (LONG, 0, 6), (SHORT, 0.7, 4)] if wide else [(SHORT, 0.7, 4)]
    ):
        start = snapshot(api, engine, group)
        row = prompt(cfg, text, temp, 48, k)
        proc.append(delta(snapshot(api, engine, group), start))
        result.append([row["visible_ms"], row["e2e_ms"]])
        plan = plus(plan, mapped(api, engine))
    diff = delta(counters(cfg), before)
    if diff["request_prefill_time_seconds_count"] != len(result):
        raise RuntimeError("Another client overlapped calibration")
    return plan, result, proc, delta(ready, entered)


def measure(server, enabled, seconds, wide, slot, probe, cap):
    cfg, api, engine, group = server
    first = identity(engine, "engine")
    only_engine(engine)
    plan, priming, priming_proc, initial_proc = calibration(server, wide)
    with Hold() as locks:
        start = time.monotonic()
        if enabled:
            locks.pin(plan, budget=cap * MIB)
        prep_ms = round(1000 * (time.monotonic() - start), 3)
        before = counters(cfg)
        since = snapshot(api, engine, group)
        baseline = system()
        start = time.monotonic()
        low = baseline["available_mib"]
        # No polling of the API during the idle interval. Sample only host RAM.
        until = start + seconds
        while (left := until - time.monotonic()) > 0:
            time.sleep(min(left, 10))
            low = min(low, available() // MIB)
            if low < 1536:
                raise MemoryError("Releasing under host pressure")
        only_engine(engine)
        if identity(engine, "engine") != first:
            raise RuntimeError("Engine restarted")
        # Do not read /metrics just before the probe. It can warm the web server.
        pre = system()
        ready = snapshot(api, engine, group)
        now = time.time()
        elapsed = time.monotonic() - start
        text, temp, k = (LONG, 0, 6) if probe == "edit" else (SHORT, 0.7, 4)
        x = prompt(cfg, text, temp, 64, k)
        after = snapshot(api, engine, group)
        counts = delta(counters(cfg), before)
        if (
            counts["request_prefill_time_seconds_count"] != 1
            or x["cached"]
            or counts["draft_tokens"] != k * counts["drafts"]
        ):
            raise RuntimeError("Non-isolated probe")
        if not x["generated"] or not x["visible_ms"]:
            raise ValueError("Empty probe")
        return dict(
            slot=slot,
            epoch=now,
            enabled=enabled,
            wide=wide,
            probe=probe,
            limit_mib=cap,
            calibration=priming,
            calibration_proc=priming_proc,
            initial_proc=initial_proc,
            resident_bytes=total(plan),
            kept_bytes=locks.size,
            skipped_bytes=locks.skipped,
            views=len(locks.views),
            prepare_ms=prep_ms,
            target_idle_s=seconds,
            idle_s=round(elapsed, 4),
            min_available_mib=low,
            baseline=baseline,
            pre=pre,
            idle_proc=delta(ready, since),
            proc=delta(after, ready),
            counts=counts,
            **x,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("server")
    parser.add_argument("out", type=Path)
    parser.add_argument("--idle", type=int, default=120)
    parser.add_argument("--arms", default="0110")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--probe", choices=["chat", "edit"], default="chat")
    parser.add_argument("--cap", type=int, default=96)
    args = parser.parse_args()
    if not (
        1 <= args.cap <= 96
        and 1 <= args.idle <= 1800
        and re.fullmatch("[01]{1,16}", args.arms)
        and re.fullmatch("[a-zA-Z0-9_-]+", args.server)
    ):
        raise ValueError("Invalid experiment settings")
    os.umask(0o077)
    dest = args.out.resolve()
    os.chdir(args.directory)
    server = read_config(args.server)
    if server[0].get("profile") != "sprint4":
        raise ValueError("Expected Sprint 4B")
    with dest.open("x") as fp:
        for i, ch in enumerate(args.arms):
            print("Start", i, int(ch), flush=True)
            row = measure(
                server, ch == "1", args.idle, args.wide, i, args.probe, args.cap
            )
            print(json.dumps(row, separators=(",", ":")), file=fp, flush=True)
            print(
                "End",
                i,
                row["visible_ms"],
                row["proc"]["api_majflt"],
                row["proc"]["engine_majflt"],
                "faults",
                round(row["kept_bytes"] / MIB, 1),
                "MiB",
                flush=True,
            )


if __name__ == "__main__":
    main()
