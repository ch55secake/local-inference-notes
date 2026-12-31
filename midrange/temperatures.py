"""Read Rake's sensors or supervise one private Focus server in the foreground."""

import argparse
import csv
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
HOST_INTERVAL = 0.225
GPU_TICKS = 6
CPU_LIMIT = 90
DISK_LIMIT = 70
QUERY = (
    "temperature.gpu,fan.speed,power.draw,"
    "clocks_event_reasons.sw_thermal_slowdown,"
    "clocks_event_reasons.hw_thermal_slowdown"
)


class Sample(NamedTuple):
    gpu: float
    cpu: float
    disk: float
    fan: float
    power: float
    software: str
    hardware: str

    def reason(self):
        if not all(0 < v < 130 for v in (self.gpu, self.cpu, self.disk)):
            return "Invalid temperature reading"
        if not (0 <= self.fan <= 100 and math.isfinite(self.power) and self.power >= 0):
            return "Invalid fan or power reading"
        for part, value, limit in (
            ("GPU", self.gpu, 82),
            ("CPU", self.cpu, CPU_LIMIT),
            ("NVMe", self.disk, DISK_LIMIT),
        ):
            if value >= limit:
                return f"{part} at {value:g}°C reached the {limit}°C test cutoff"
        if self.software != "Not Active" or self.hardware != "Not Active":
            return "GPU thermal slowdown reported or unavailable"
        if self.gpu >= 72 and self.fan == 0:
            return "No GPU fan activity reported at or above 72°C"
        return ""

    def display(self):
        return (
            f"GPU {self.gpu:.1f}°C, CPU {self.cpu:.1f}°C, NVMe {self.disk:.1f}°C, "
            f"GPU fan {self.fan:.0f}%, board {self.power:.1f} W"
        )


def host_temperatures(root=Path("/sys/class/hwmon")):
    """Read sysfs without starting an NVIDIA utility for each CPU check."""
    points = {"k10temp": [], "nvme": []}
    for node in root.glob("hwmon*"):
        name = (node / "name").read_text().strip()
        if name in points:
            for path in node.glob("temp*_input"):
                value = int(path.read_text()) / 1000
                if not 0 < value < 130:
                    raise ValueError(f"Invalid temperature from {name}")
                points[name].append(value)
    if not all(points.values()):
        raise ValueError("Expected both k10temp and NVMe sensors")
    return max(points["k10temp"]), max(points["nvme"])


def check_host():
    cpu, disk = host_temperatures()
    for part, value, limit in (("CPU", cpu, CPU_LIMIT), ("NVMe", disk, DISK_LIMIT)):
        if value >= limit:
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            raise RuntimeError(
                f"{stamp} {part} at {value:g}°C reached the {limit}°C test cutoff"
            )


def read(root=Path("/sys/class/hwmon")):
    """Check one NVIDIA GPU and the highest k10temp and NVMe input readings."""
    response = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + QUERY, "--format=csv,noheader,nounits"],
        text=True,
        timeout=4,
    )
    (row,) = csv.reader(response.splitlines(), skipinitialspace=True)
    gpu, fan, power, sw, hw = row
    cpu, disk = host_temperatures(root)
    return Sample(
        float(gpu),
        cpu,
        disk,
        float(fan),
        float(power),
        sw,
        hw,
    )


def poll(*, raw=False, show=True):
    sample = read()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    reason = sample.reason()
    if raw:
        print(stamp, *sample, sep=",", flush=True)
    elif show or reason:
        print(stamp, sample.display(), file=sys.stderr, flush=True)
    if reason:
        raise RuntimeError(reason)


def stop_group(child):
    """Signal only the new session we started, while its leader is still ours."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
    except ProcessLookupError:
        child.wait(timeout=5)


def supervise(name, raw):
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Choose a simple server name")
    launcher = ROOT / "chat9.sh"
    if not launcher.is_file():
        raise ValueError("Start from an installed Focus client")
    if any(os.path.lexists(ROOT / (name + suffix)) for suffix in (".pid", ".local")):
        raise ValueError("An endpoint with that name already exists")
    poll(raw=raw)
    if not raw:
        print(
            "Foreground test cutoffs are GPU 82°C, CPU 90°C and NVMe 70°C. "
            "Keep this terminal open. Ctrl-C stops this server.",
            file=sys.stderr,
            flush=True,
        )
    child = subprocess.Popen(
        ["bash", "chat9.sh", name], cwd=ROOT, start_new_session=True
    )
    try:
        count = 0
        while True:
            try:
                return child.wait(timeout=HOST_INTERVAL)
            except subprocess.TimeoutExpired:
                count += 1
                if count % GPU_TICKS:
                    check_host()
                else:
                    poll(raw=raw, show=count % (GPU_TICKS * 10) == 0)
    finally:
        stop_group(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", metavar="NAME", help="Launch a supervised server")
    parser.add_argument("--csv", action="store_true", help="Log every sample on stdout")
    args = parser.parse_args()

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        if args.serve is not None:
            return supervise(args.serve, args.csv)
        poll(raw=args.csv)
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        csv.Error,
        subprocess.SubprocessError,
    ) as e:
        print(f"Temperature check failed. {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
