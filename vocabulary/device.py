"""Summarize half-second NVIDIA samples in the UTC measurement window."""

import argparse
import csv
import json
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

from analyse import DATA, read, write

HERE = Path(__file__).resolve().parent


def samples(path):
    with path.open() as source:
        for row in csv.reader(source, skipinitialspace=True):
            clock, degrees, watts, util, used, mhz, throttle = row
            when = datetime.strptime(clock, "%Y/%m/%d %H:%M:%S.%f")
            stamp = when.replace(tzinfo=UTC).timestamp()
            assert throttle in {"Active", "Not Active"}
            assert float(degrees) > 0 and 0 <= int(util) <= 100
            yield (
                stamp,
                float(degrees),
                float(watts),
                int(util),
                int(used),
                int(mhz),
                throttle == "Active",
            )


def describe(folder):
    rows = [r for r in read(folder / "result.jsonl") if r["group"] != "prime"]
    meta = folder / "experiment.json"
    config = json.loads(meta.read_text()) if meta.is_file() else {}
    if config:
        warm = read(folder / "prime.jsonl")
        assert len(warm) == 2 * len(config["arms"])
        assert all(r["case"].startswith("prime-") for r in warm)
        assert [r["number"] for r in warm + rows] == list(range(len(warm + rows)))
        assert len(rows) == len(config["arms"]) * len(
            {(r["case"], r["rep"]) for r in rows}
        )
    start, end = rows[0]["epoch"], rows[-1]["epoch"] + rows[-1]["e2e_ms"] / 1000
    all_data = list(samples(folder / "samples.gpu"))
    assert all(i[0] <= j[0] for i, j in pairwise(all_data))
    assert all_data[0][0] <= start + 1 and all_data[-1][0] >= end - 2
    body = [v for v in all_data if start <= v[0] <= end]
    assert len(body) > 2
    ts, temp, watts, util, used, mhz, limit = zip(*body, strict=True)
    first = all_data[0][4]
    return {
        "run": folder.name,
        "requests": len(rows),
        "engine_s": config.get("engine_s"),
        "prime_s": config.get("prime_s"),
        "requests_s": sum(r["e2e_ms"] for r in rows) / 1000,
        "window_s": end - start,
        "samples": len(ts),
        "max_sampling_gap_s": max(b - a for a, b in pairwise(ts)),
        "initial_mib": first,
        "peak_window_mib": max(used),
        "peak_entire_run_mib": max(v[4] for v in all_data),
        "added_window_mib": max(used) - first if config else None,
        "median_c": median(temp),
        "max_c": max(temp),
        "median_w": median(watts),
        "max_w": max(watts),
        "median_util_pct": median(util),
        "median_mhz": median(mhz),
        "sw_thermal_samples": sum(limit),
    }


def main(out):
    data = [
        describe(f) for f in sorted(DATA.iterdir()) if (f / "result.jsonl").is_file()
    ]
    write(out / "device.csv", data)
    print(len(data), "measurement windows checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    main(p.parse_args().out)
