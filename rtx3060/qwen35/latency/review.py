"""Rebuild latency tables from the local traces. Needs Python 3.10+."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
SUBJECT = {
    "c": "cheese",
    "h": "chocolate",
    "s": "spices",
    "m": "maps",
    "b": "bread",
    "j": "jazz",
    "w": "sunset",
}


def save(name, rows):
    if not rows:
        return
    with (HERE / name).open("w", newline="") as out:
        csvout = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(rows)


def traces(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def faults(a, b, role):
    return b[role]["maj"] - a[role]["maj"]


def inspect(row):
    events = row["chunks"]
    visible = row["visible_chunks_ms"]
    assert visible[0] == row["visible_ms"] and visible[-1] <= row["e2e_ms"]
    assert all(a[0] <= b[0] and a[1] < b[1] for a, b in pairwise(events))
    assert events[-1][1] == row["generated"]
    assert row["digest"] == hashlib.sha256(row["reply"].encode()).hexdigest()
    if row["limit"] == 1536:
        assert row["finish"] == "stop"
    streamed = row["generated"] - events[0][1]
    duration = (events[-1][0] - events[0][0]) / 1000
    assert abs(streamed / duration - row["decode_tps"]) < 1e-5
    samples = sorted(row["samples"], key=lambda r: r["t"])
    start, end = samples[0], samples[-1]
    times = [1000 * (s["t"] - row["start"]) for s in samples]
    gaps = [b - a for a, b in pairwise(visible)]
    stalls = []
    for left, right in pairwise(visible):
        if right - left <= 100:
            continue
        a = max([i for i, t in enumerate(times) if t <= left], default=0)
        b = min(
            [i for i, t in enumerate(times) if t >= right], default=len(samples) - 1
        )
        tokens = max((n for t, n in events if t <= left), default=0)
        new = max((n for t, n in events if t <= right), default=0)
        stalls.append(
            {
                "run": row["run"],
                "idx": row["index"] + 1,
                "case": SUBJECT[row["case"]],
                "at_ms": round(left, 2),
                "gap_ms": round(right - left, 2),
                "before": tokens,
                "burst": new - tokens,
                "sample_start_ms": round(times[a], 2),
                "sample_end_ms": round(times[b], 2),
                "api_faults": faults(samples[a], samples[b], "api"),
                "engine_faults": faults(samples[a], samples[b], "engine"),
                "client_faults": faults(samples[a], samples[b], "client"),
                "blocked": "/".join(
                    sorted(
                        {
                            s[role]["wchan"]
                            for s in samples[a : b + 1]
                            for role in ("api", "engine", "client")
                            if s[role]["wchan"]
                        }
                    )
                ),
            }
        )
    return {
        "run": row["run"],
        "idx": row["index"] + 1,
        "case": SUBJECT[row["case"]],
        "output_tokens": row["generated"],
        "finish": row["finish"],
        "elapsed_ms": round(row["e2e_ms"], 2),
        "prefill_ms": round(row["prefill_ms"], 2) if "prefill_ms" in row else "",
        "visible_ms": round(visible[0], 2),
        "decode_tps": round(row["decode_tps"], 2),
        "overall_tps": round(row["generated"] * 1000 / row["e2e_ms"], 2),
        "gap_p50_ms": round(median(gaps), 2),
        "gap_p95_ms": round(percentile(gaps, 0.95), 2),
        "gap_p99_ms": round(percentile(gaps, 0.99), 2),
        "gap_max_ms": round(max(gaps), 2),
        "gaps_over_100_ms": len(stalls),
        "api_faults": faults(start, end, "api"),
        "engine_faults": faults(start, end, "engine"),
        "client_faults": faults(start, end, "client"),
        "io_psi_pct": round(
            (end["io"] - start["io"]) / 1e4 / (end["t"] - start["t"]), 2
        ),
        "memory_psi_pct": round(
            (end["memory"] - start["memory"]) / 1e4 / (end["t"] - start["t"]), 2
        ),
        "min_available_mib": min(s["avail"] for s in samples) // 1024,
        "sha256": row["digest"],
    }, stalls


def starts():
    rows = []
    for path in sorted(DATA.glob("*.startup")):
        samples = traces(path)
        gpu = list(
            csv.reader(path.with_suffix(".startup-gpu").read_text().splitlines())
        )
        birth = samples[0]["api"]["born"]
        times = {}
        for sample in samples:
            if "phase" in sample:
                times.setdefault(sample["phase"], round(sample["mono"] - birth, 2))
        row = {
            "run": path.stem,
            "first_observation_s": round(samples[0]["mono"] - birth, 2),
        }
        row.update(
            {
                k + "_s": times.get(k, "")
                for k in ("start", "load", "gpu", "drop", "warm", "capture", "ready")
            }
        )
        for role in ("api", "engine"):
            data = [s[role] for s in samples if role in s]
            row[role + "_peak_swap_mib"] = round(
                max(s["VmSwap"] for s in data) / 1024, 1
            )
            row[role + "_final_swap_mib"] = round(data[-1]["VmSwap"] / 1024, 1)
            row[role + "_major_faults"] = data[-1]["maj"]
            row[role + "_read_gib"] = round(data[-1]["read"] / 2**30, 2)
        row["peak_device_mib"] = max(int(r[1]) for r in gpu)
        row["high_mib"] = (samples[-1].get("high") or 0) // 2**20 or ""
        row["high_events"] = samples[-1].get("high_events", "")
        row["swap_limit_mib"] = samples[-1].get("swap.max")
        if row["swap_limit_mib"] is not None:
            row["swap_limit_mib"] //= 2**20
        row["max_cgroup_swap_mib"] = (
            max((s.get("swap.current", 0) or 0) for s in samples) // 2**20
            if "swap.current" in samples[-1]
            else ""
        )
        row["peak_cgroup_file_mib"] = max(s["vm"] for s in samples) // 2**20
        row["windowed"] = samples[-1].get("windowed", "")
        row["min_free_mib"] = min(s["MemFree"] for s in samples) // 1024
        row["min_available_mib"] = min(s["MemAvailable"] for s in samples) // 1024
        rows.append(row)
    save("starts.csv", rows)


def main():
    starts()
    all_rows = sorted(
        (r for path in DATA.glob("*.jsonl") for r in traces(path)),
        key=lambda r: r["epoch"],
    )
    per_run = defaultdict(list)
    timing = []
    gaps = []
    for row in all_rows:
        result, stalls = inspect(row)
        gaps.extend(stalls)
        timing.append(result)
        per_run[row["run"]].append(result)
    save("timings.csv", timing)
    save("stalls.csv", gaps)
    by_name = {r["run"]: r for r in all_rows}
    same = {}
    for record in all_rows:
        if record["case"] in ("c", "h") and (
            record["limit"],
            record["temperature"],
            record["seed"],
        ) == (1536, 0.7, 359):
            expected = same.setdefault(record["case"], record["reply"])
            assert record["reply"] == expected, (record["run"], record["case"])
    summary = []
    for name, rows in per_run.items():
        seconds = sum(r["elapsed_ms"] for r in rows) / 1000
        total = sum(r["output_tokens"] for r in rows)
        row = by_name[name]
        limit = row.get("limits", {})
        if name.startswith("io"):
            expected_bps = 2097152 if name[3] == "a" else 1048576
            assert f"rbps={expected_bps} " in limit["io.max"]
            assert limit["memory.high"] == str(6 * 2**30)
            assert int(limit["memory.swap.max"]) == (
                0 if name[2] == "2" else 1536 * 2**20
            )
        summary.append(
            {
                "run": name,
                "cases": " ".join(r["case"] for r in rows),
                "n": len(rows),
                "tokens": total,
                "seconds": round(seconds, 4),
                "overall_tps": round(total / seconds, 2),
                "median_first_ms": round(median(r["visible_ms"] for r in rows), 2),
                "max_first_ms": max(r["visible_ms"] for r in rows),
                "max_gap_ms": max(r["gap_max_ms"] for r in rows),
                "over_100_ms": sum(r["gaps_over_100_ms"] for r in rows),
                "api_major_faults": sum(r["api_faults"] for r in rows),
                "engine_major_faults": sum(r["engine_faults"] for r in rows),
                "client_major_faults": sum(r["client_faults"] for r in rows),
                "device_mib": max(
                    int(parts[3])
                    for parts in csv.reader(
                        (DATA / (name + ".gpu")).read_text().splitlines()
                    )
                ),
                "io_max": limit.get("io.max", ""),
                "swap_max": limit.get("memory.swap.max", ""),
            }
        )
        print(
            f"{name:<13} {len(rows):>3} replies  {total / seconds:>5.1f} tok/s incl. wait  "
            f"{seconds:>6.2f} s  first med {median(r['visible_ms'] for r in rows):>6.1f} ms  "
            f"max gap {max(r['gap_max_ms'] for r in rows):>6.1f} ms  "
            f"over 100 ms {sum(r['gaps_over_100_ms'] for r in rows)}"
        )
    save("summary.csv", summary)


if __name__ == "__main__":
    main()
