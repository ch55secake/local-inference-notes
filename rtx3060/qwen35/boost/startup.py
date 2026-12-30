"""Sample a private vLLM server while it starts up on Linux."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

tag = sys.argv[1]
if not re.fullmatch("[a-zA-Z0-9_-]+", tag):
    raise ValueError("Invalid server name")
api = int(Path(tag + ".pid").read_text())
cg = Path(
    "/sys/fs/cgroup" + Path(f"/proc/{api}/cgroup").read_text().split("0::")[-1].strip()
)


def process(p):
    r = Path("/proc") / str(p)
    a = (r / "stat").read_text().rsplit(")", 1)[1].split()
    keys = {"VmRSS", "VmSwap", "RssFile", "RssAnon", "VmLck"}
    return dict(
        state=a[0],
        maj=int(a[9]),
        ticks=int(a[11]) + int(a[12]),
        born=int(a[19]) / os.sysconf("SC_CLK_TCK"),
        read=int(re.search(r"\bread_bytes: (\d+)", (r / "io").read_text())[1]),
        **{
            x.split(":")[0]: int(x.split()[1])
            for x in (r / "status").read_text().splitlines()
            if x.split(":")[0] in keys
        },
    )


def measure():
    log = Path(tag + ".log").read_text(errors="ignore")
    name = re.search(r"EngineCore pid=(\d+)", log)
    sample = {"mono": time.monotonic(), "t": time.time(), "api": process(api)}
    if name:
        sample["engine"] = process(int(name[1]))
    sample.update(
        {
            k: int(
                (cg / (k + ".pressure")).read_text().split("total=")[1].splitlines()[0]
            )
            for k in ("memory", "io", "cpu")
        }
    )
    sample.update(
        {
            k: int(v)
            for k, v in re.findall(
                r"^(MemFree|MemAvailable|SwapFree|Dirty):\s+(\d+)",
                Path("/proc/meminfo").read_text(),
                re.MULTILINE,
            )
        }
    )
    sample["vm"] = int(
        re.search(r"^file (\d+)", (cg / "memory.stat").read_text(), re.MULTILINE)[1]
    )
    for key in ("current", "peak", "swap.current", "swap.max", "high"):
        raw = (cg / ("memory." + key)).read_text().strip()
        sample[key] = int(raw) if raw.isdecimal() else None
    sample["high_events"] = int(
        re.search(r"^high (\d+)", (cg / "memory.events").read_text(), re.MULTILINE)[1]
    )
    sample["windowed"] = "Read model-00001-of-00003.safetensors in" in log
    for event, needle in [
        ("start", "version 0.36.0"),
        ("load", "Loading model from scratch"),
        ("gpu", "Model loading took"),
        ("drop", "of checkpoint page cache"),
        ("warm", "JIT kernel warmup finished"),
        ("capture", "Graph capturing finished"),
        ("ready", "Application startup complete"),
    ]:
        if needle in log:
            sample["phase"] = event
    return sample


with Path(tag + ".startup").open("x") as f, Path(tag + ".startup-gpu").open("x") as g:
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,memory.used,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
            "--loop-ms=500",
        ],
        stdout=g,
    )
    try:
        while True:
            s = measure()
            print(json.dumps(s, separators=(",", ":")), file=f, flush=True)
            if s.get("phase") == "ready":
                break
            time.sleep(0.5)
    finally:
        monitor.terminate()
        monitor.wait(20)
print("startup seconds", round(s["mono"] - s["api"]["born"], 2))
