"""Describe the private scope and whole-GPU startup samples."""

import csv
import json
from pathlib import Path

from analyse import write

HERE = Path(__file__).resolve().parent


def stages(data):
    events = []
    first = data[0]["api"]["born"]
    last = first
    io = 0
    for s in data:
        event = s.get("phase")
        if not event or (events and events[-1]["phase"] == event):
            continue
        events.append(
            {
                "phase": event,
                "seconds": s["mono"] - first,
                "interval": s["mono"] - last,
                "interval_io_stall_s": (s["io"] - io) / 1e6,
                "interval_io_stall_pct": 100
                * (s["io"] - io)
                / 1e6
                / (s["mono"] - last),
                "ram_mib": s["current"] / 2**20,
                "peak_mib": s["peak"] / 2**20,
                "swap_mib": s["swap.current"] / 2**20,
                "scope_high_events": s["high_events"],
                "available_mib": s["MemAvailable"] / 1024,
            }
        )
        last = s["mono"]
        io = s["io"]
    return events


def review(label):
    print(label)
    data = [
        json.loads(x) for x in (HERE / f"data/{label}.startup").read_text().splitlines()
    ]
    rows = stages(data)
    if not rows or rows[-1]["phase"] != "ready":
        raise ValueError("Incomplete startup")
    with (HERE / f"data/{label}.startup-gpu").open() as f:
        gpu = list(csv.reader(f, skipinitialspace=True))
    warm = json.loads((HERE / f"data/{label}.warm").read_text())
    if not len(warm["probes"]) == 8 or warm["phase"] != "ready":
        raise ValueError("Incomplete warmup")
    print(
        "First sample, seconds after launch",
        round(data[0]["mono"] - data[0]["api"]["born"], 2),
    )
    print("HTTP health and warmup, seconds", warm["health_s"], warm["warm_s"])
    print("Peak VRAM, MiB", max(int(s[1]) for s in gpu))
    print("Maximum scope swap, bytes", max(s["swap.current"] for s in data))
    print(
        "Stalled on I/O by first observed HTTP startup, seconds", data[-1]["io"] / 1e6
    )
    for row in rows:
        print(
            row["phase"],
            round(row["seconds"], 2),
            round(row["interval_io_stall_pct"], 1),
            "% waiting",
        )

    return rows, warm["probes"]


def main():
    phases = []
    warmups = []
    for label in ("look", "large"):
        if label == "large" and not (HERE / "data/large.startup").exists():
            continue
        a, b = review(label)
        phases.extend({"server": label, **row} for row in a)
        warmups.extend({"server": label, **row} for row in b)
    write(HERE / "phases.csv", phases)
    write(HERE / "warmup.csv", warmups)


if __name__ == "__main__":
    main()
