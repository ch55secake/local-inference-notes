"""Time complete essays on an isolated Qwen server and sample Linux waits."""

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from messages import request
from prefill import snapshot

NOW = time.perf_counter
PROC = Path("/proc")
CASES = {
    "c": "Write me a short essay about cheese",
    "h": "Write me a short essay about chocolate",
    "w": "Explain how the colours of a sunset change through the evening.",
    "s": "Write me a short essay about spices",
    "m": "Write me a short essay about maps",
    "b": "Write me a short essay about bread",
    "j": "Write me a short essay about jazz",
}


def proc(pid):
    path = PROC / str(pid)
    raw = (path / "stat").read_text().rsplit(")", 1)[1].split()
    run, wait, _ = map(int, (path / "schedstat").read_text().split())
    return {
        "state": raw[0],
        "min": int(raw[7]),
        "maj": int(raw[9]),
        "ticks": int(raw[11]) + int(raw[12]),
        "run_ns": run,
        "wait_ns": wait,
        "wchan": (path / "wchan").read_text().strip() if raw[0] == "D" else "",
        "disk": int(re.search(r"\bread_bytes: (\d+)", (path / "io").read_text())[1]),
    }


def sample(pids, cgroup):
    data = {"t": NOW()}
    data.update({name: proc(pid) for name, pid in pids.items()})
    for kind in ("cpu", "memory", "io"):
        text = (PROC / "pressure" / kind).read_text()
        data[kind] = int(text.split("total=")[1].splitlines()[0])
        if cgroup is not None:
            text = (cgroup / (kind + ".pressure")).read_text()
            data["job_" + kind] = int(text.split("total=")[1].splitlines()[0])
    info = (PROC / "meminfo").read_text()
    data["avail"] = int(re.search(r"MemAvailable:\s+(\d+)", info)[1])
    data["dirty"] = int(re.search(r"Dirty:\s+(\d+)", info)[1])
    data["end"] = NOW()
    return data


def mark(folder, mode):
    roles = ("api", "engine")
    if mode != "same":
        order = f"{time.time_ns()} {mode}"
        temp = folder / "request.new"
        temp.write_text(order)
        temp.replace(folder / "request")
    end = NOW() + 30
    while True:
        data = {k: json.loads((folder / (k + ".json")).read_text()) for k in roles}
        if mode == "same" or all(item["order"] == order for item in data.values()):
            if any("error" in item for item in data.values()):
                raise RuntimeError(data)
            return data
        if NOW() > end:
            raise TimeoutError("No response from trial server")
        time.sleep(0.07)


def describe(name, reply):
    chunks = reply["chunks"]
    gaps = sorted(b[0] - a[0] for a, b in itertools.pairwise(chunks)) or [0]
    samples = reply["samples"]
    start, finish = samples[0], samples[-1]
    summary = []
    for key in ("api", "engine", "client"):
        if key in start:
            a, b = start[key], finish[key]
            summary.append(
                f"{key} {b['maj'] - a['maj']}f {(b['disk'] - a['disk']) / 2**20:.2f}M"
            )
    pressure = " ".join(
        f"{k} {(finish[k] - start[k]) / 1000:.0f}ms"
        for k in ("io", "memory", "cpu", "job_io", "job_memory", "job_cpu")
        if k in start
    )
    print(
        f"{name} {reply['generated']}tok {reply['digest'][:8]} {reply['finish']} "
        f"{reply['e2e_ms'] / 1000:.3f}s {reply['decode_tps'] or 0:.1f}tok/s "
        f"first {reply['visible_ms']:.0f}ms pf {reply.get('prefill_ms', -1):.0f}ms "
        f"p50/99/max {gaps[len(gaps) // 2]:.0f}/{gaps[math.ceil(0.99 * len(gaps)) - 1]:.0f}/{max(gaps):.0f}ms "
        f"over100 {sum(g > 100 for g in gaps)} " + " ".join(summary) + " " + pressure,
        flush=True,
    )


def run(opts):
    cfg = json.loads(Path(opts.server + ".local").read_text())
    pids = {"api": int(Path(opts.server + ".pid").read_text())}
    details = {}
    trial = Path(opts.server + ".trial")
    if trial.exists():
        details = mark(Path(trial.read_text().strip()), opts.mode)
        pids.update({k: x["pid"] for k, x in details.items()})
        for who, details_for in details.items():
            print(
                who,
                {k: v for k, v in details_for.items() if k != "candidates"},
                flush=True,
            )
    else:
        if opts.mode != "same":
            raise RuntimeError("This server has no trial control")
        if opts.engine:
            pids.update(engine=opts.engine)
    pids["client"] = os.getpid()
    if not opts.sequence:
        return
    cpath = (PROC / str(pids["api"]) / "cgroup").read_text().split("0::")[-1].strip()
    group = Path("/sys/fs/cgroup") / cpath.lstrip("/")
    limits = {
        name: (group / name).read_text().strip()
        for name in ("memory.high", "memory.swap.max", "io.max")
        if (group / name).is_file()
    }
    if not all((group / (k + ".pressure")).exists() for k in ("io", "cpu", "memory")):
        group = None
    done = threading.Event()
    samples = [sample(pids, group)]

    def observer():
        while not done.wait(0.09):
            samples.append(sample(pids, group))

    with (
        Path(opts.name + ".jsonl").open("x") as out,
        Path(opts.name + ".gpu").open("x") as gpu,
    ):
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                (
                    "--query-gpu=timestamp,utilization.gpu,power.draw,memory.used,"
                    "temperature.gpu,clocks.sm,clocks_event_reasons.sw_thermal_slowdown"
                ),
                "--format=csv,noheader,nounits",
                "--loop-ms=500",
            ],
            stdout=gpu,
        )
        sampling = threading.Thread(target=observer, daemon=True)
        sampling.start()
        try:
            previous = snapshot(cfg) if opts.metrics else None
            for idx, key in enumerate(opts.sequence):
                turns = [{"role": "user", "content": CASES[key]}]
                anchor = len(samples)
                samples.append(sample(pids, group))
                epoch = time.time()
                data = request(cfg, turns, opts.temperature, opts.seed, opts.limit)
                samples.append(sample(pids, group))
                data.update(
                    epoch=epoch,
                    samples=samples[anchor:],
                    case=key,
                    trial=details,
                    limits=limits,
                    run=opts.name,
                    index=idx,
                    messages=turns,
                    digest=hashlib.sha256(data["reply"].encode()).hexdigest(),
                )
                if previous is not None:
                    after = snapshot(cfg)
                    diff = {k: v - previous[k] for k, v in after.items()}
                    assert diff["request_prefill_time_seconds_count"] == 1, diff
                    data.update(
                        prefill_ms=diff["request_prefill_time_seconds_sum"] * 1000,
                        queue_ms=diff["request_queue_time_seconds_sum"] * 1000,
                        first_ms=diff["time_to_first_token_seconds_sum"] * 1000,
                    )
                    previous = after
                out.write(json.dumps(data, separators=(",", ":")) + "\n")
                out.flush()
                describe(opts.name + "-" + key, data)
                if idx + 1 < len(opts.sequence) and opts.idle:
                    time.sleep(opts.idle)
        finally:
            done.set()
            sampling.join()
            monitor.terminate()
            monitor.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("name")
    parser.add_argument("sequence", nargs="?", default="")
    parser.add_argument(
        "--mode",
        choices=("same", "mark", "release", "128", "256", "384", "512", "640", "768"),
        default="same",
    )
    parser.add_argument("--engine", type=int)
    parser.add_argument("--limit", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=359)
    parser.add_argument("--idle", type=float, default=0)
    parser.add_argument("--metrics", action="store_true")
    opts = parser.parse_args()
    if (
        not all(re.fullmatch(r"[a-zA-Z0-9_-]+", x) for x in (opts.server, opts.name))
        or not set(opts.sequence) <= CASES.keys()
    ):
        parser.error("Bad name or prompt sequence")
    run(opts)


if __name__ == "__main__":
    main()
