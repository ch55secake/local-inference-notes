"""Optional, untimed check between serial requests on the shared Linux host.

A foreground supervisor watches sensors independently during each request.
Optional pauses for GPU cooling and active builds count in wall time.
"""

import os
import subprocess
import time
from pathlib import Path


def k10temp():
    values = [
        int(sensor.read_text()) / 1000
        for node in Path("/sys/class/hwmon").glob("hwmon*")
        if (node / "name").read_text().strip() == "k10temp"
        for sensor in node.glob("temp*_input")
    ]
    if not values or min(values) <= 0 or max(values) >= 125:
        raise ValueError("No reliable CPU temperature reading")
    return max(values)


def building():
    status = subprocess.run(
        ["pgrep", "-x", "Runner.Worker"],
        stdout=subprocess.DEVNULL,
        timeout=1,
        check=False,
    )
    if status.returncode not in (0, 1):
        raise RuntimeError("Unable to read runner status")
    return status.returncode == 0


def gpu_temperature():
    from temperatures import read

    sample = read()
    reason = sample.reason()
    if reason:
        raise RuntimeError(reason)
    return sample.gpu


def cooldown(name, log):
    checked_at = time.perf_counter()
    start = time.monotonic()
    high = now = gpu_temperature()
    count = 0
    if high >= 67:
        while now > 52:
            if time.monotonic() - start >= 90:
                raise TimeoutError("Waiting for GPU headroom")
            time.sleep(1.0)
            count += 1
            now = gpu_temperature()
    with log.open("a") as stream:
        print(
            name,
            high,
            now,
            count,
            round(time.monotonic() - start, 5),
            checked_at,
            file=stream,
        )


def before(name, state):
    if os.environ.get("RAKE_COOL_GAPS") == "1":
        cooldown(name, state.with_name("gaps.log"))
    exclusive = os.environ.get("RAKE_WAIT_FOR_BUILD") == "1"
    if (k10temp() < 79 and not exclusive) or not building():
        return
    started = time.monotonic()
    with state.open("a") as log:
        print(name, "hold", time.strftime("%FT%T"), file=log, flush=True)
        clear = 0
        while clear < 4:
            if time.monotonic() - started > 180:
                raise TimeoutError("Waiting for CPU headroom")
            time.sleep(1.0)
            ready = k10temp() <= 74 and (not exclusive or not building())
            clear = clear + 1 if ready else 0
        print(
            name,
            "submit",
            time.strftime("%FT%T"),
            round(time.monotonic() - started, 3),
            file=log,
            flush=True,
        )
