"""Supervise one foreground vLLM experiment while other jobs can run.

Run from an unpacked research worker with no existing shared.csv. This
observes the runner process count and never starts, signals or pauses it.
"""

import csv
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import temperatures


def worker_count(proc=Path("/proc")):
    """Count Linux process names without spawning a process during model load."""
    count = 0
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            label = (entry / "comm").read_bytes().removesuffix(b"\n")
        except (FileNotFoundError, ProcessLookupError):
            # A process can exit after the directory listing.
            continue
        count += label == b"Runner.Worker"
    return count


def sample(writer, stream):
    reading = temperatures.read()
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())
    print(stamp, *reading, sep=",", flush=True)
    if reading.reason() or reading.gpu >= 80:
        raise RuntimeError(reading.reason() or "GPU test limit")
    jobs = worker_count()
    with Path("/proc/meminfo").open() as info:
        available = next(
            int(x.split()[1]) for x in info if x.startswith("MemAvailable:")
        )
    writer.writerow([stamp, jobs, available, os.getloadavg()[0]])
    stream.flush()


def main():
    if sys.argv[1:3] != ["run", "bash"] or len(sys.argv) < 4:
        raise SystemExit("Expected run bash swift/launch.sh NAME sprint4")

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    with Path("shared.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sampled_at", "workers", "available_kib", "load1"])
        sample(writer, stream)
        child = subprocess.Popen(sys.argv[2:], start_new_session=True)
        try:
            count = 0
            while True:
                try:
                    return child.wait(timeout=temperatures.HOST_INTERVAL)
                except subprocess.TimeoutExpired:
                    count += 1
                    if count % temperatures.GPU_TICKS:
                        temperatures.check_host()
                    else:
                        sample(writer, stream)
        finally:
            temperatures.stop_group(child)


if __name__ == "__main__":
    sys.exit(main())
