"""Sample system-wide CPU and memory counters during the benchmark only."""

import csv
import sys
import time
from pathlib import Path


def cpu():
    head = Path("/proc/stat").read_text().splitlines()[0]
    xs = [int(n) for n in head.split()[1:9]]
    return time.perf_counter(), sum(xs), xs[3], xs[4]


def pressure(kind):
    return int(
        Path(f"/proc/pressure/{kind}").read_text().splitlines()[0].split("total=")[-1]
    )


def available():
    return int(
        next(
            x
            for x in Path("/proc/meminfo").read_text().splitlines()
            if x.startswith("MemAvailable:")
        ).split()[1]
    )


def sample():
    return (*cpu(), pressure("cpu"), pressure("io"), available())


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "start_s",
        "end_s",
        "cpu_idle_pct",
        "iowait_pct",
        "cpu_wait_pct",
        "io_pressure_pct",
        "available_mib",
    ]
)
a = sample()
while True:
    time.sleep(0.5)
    b = sample()
    if b[1] > a[1] and b[0] > a[0]:
        ratios = [100 * (b[i] - a[i]) / (b[1] - a[1]) for i in [2, 3]]
        ratios.extend((b[i] - a[i]) / (1e4 * (b[0] - a[0])) for i in [4, 5])
        writer.writerow(
            [round(a[0], 6), round(b[0], 6)]
            + [round(x, 3) for x in ratios]
            + [round(b[6] / 1024)]
        )
        sys.stdout.flush()
    a = b
