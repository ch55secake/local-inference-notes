"""Sample Linux whole-device counters while the chat server starts."""

import argparse
import json
import re
import time
from pathlib import Path


def sample(device):
    state = list(map(int, device.read_text().split()))
    return [time.time(), *state[:11]]


def delta(a, b):
    dt = b[0] - a[0]
    d = [j - i for i, j in zip(a, b, strict=True)]
    if dt <= 0 or min(d[1:9] + d[10:]) < 0:
        raise ValueError("Clock or counters moved backwards")
    return {
        "t": b[0],
        "s": round(dt, 4),
        "read_mib_sec": round(d[3] / (2048 * dt), 3),
        "write_mib_sec": round(d[7] / (2048 * dt), 3),
        "read_ms": round(d[4] / d[1], 3) if d[1] else None,
        "write_ms": round(d[8] / d[5], 3) if d[5] else None,
        "reads": d[1],
        "writes": d[5],
        "busy_pct": round(d[10] / (10 * dt), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("device", help="Linux block device name, e.g. sda")
    args = parser.parse_args()
    for value in (args.name, args.device):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            parser.error("Use plain names")
    pid = Path(args.name + ".pid")
    ready = Path(args.name + ".warm")
    if not pid.is_file() or ready.exists():
        parser.error("Start monitoring between launch and readiness")
    device = Path("/sys/block") / args.device / "stat"
    start = previous = sample(device)
    with Path(args.name + "disk.report").open("x") as out:
        while pid.exists() and not ready.is_file() and time.time() - start[0] < 900:
            time.sleep(2)
            current = sample(device)
            print(json.dumps(delta(previous, current)), file=out, flush=True)
            previous = current
    if previous is not start:
        print(delta(start, previous))


if __name__ == "__main__":
    main()
