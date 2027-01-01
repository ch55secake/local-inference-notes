"""Integrate the GPU board readings over complete blocks of nine visits."""

import csv
from datetime import UTC, datetime
from itertools import pairwise
from statistics import median


def samples(path, require):
    with path.open() as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        header = next(rows)
        require(header[0] == "timestamp" and header[4] == "power.draw [W]", path)
        series = []
        for row in rows:
            t = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            watts = float(row[4])
            require(0 <= watts <= 250, path)
            series.append((t.replace(tzinfo=UTC).timestamp(), watts))
    require(len(series) >= 2, path)
    require(all(0 < v[0] - u[0] < 2 for u, v in pairwise(series)), path)
    return series


def integrate(points, start, end, lag=0.5):
    """Linear interpolation with constant extension at the recording edges.

    Shift the integration window forward by half the preceding second to
    place each rolling average at its midpoint. Return joules and the
    duration outside the sample range. Times are in seconds.
    """
    if end <= start:
        raise ValueError("Reversed interval")
    start += lag
    end += lag
    before = max(0, points[0][0] - start)
    after = max(0, end - points[-1][0])
    if before + after >= end - start:
        raise ValueError("No board samples covering the interval")
    energy = before * points[0][1] + after * points[-1][1]
    for (a, x), (b, y) in pairwise(points):
        lo = max(a, start)
        hi = min(b, end)
        if hi > lo:
            power = x + (y - x) * ((lo - a) + (hi - lo) / 2) / (b - a)
            energy += power * (hi - lo)
    return energy, before + after


def readings(path):
    if not path.exists():
        return []
    with path.open() as f:
        return [
            (
                datetime.fromisoformat(r["sampled_at"]).replace(tzinfo=UTC).timestamp(),
                float(r["gpu_c"]),
                float(r["fan_pct"]),
            )
            for r in csv.DictReader(f)
        ]


def chat_window(rows, points, require):
    """Map monotonic terminal times to the platform clock used by nvidia-smi."""
    offsets = [r["epoch"] - r["start"] for r in rows]
    require(max(offsets) - min(offsets) < 0.1, "Terminal clock drift")
    epoch = median(offsets)
    start = rows[0]["start"] - rows[0]["checks_s"] + epoch
    end = rows[-1]["end"] + epoch
    # The GPU trace starts before the driver and its fixture generation.
    # Check actual coverage of both edges and all requests, not just duration.
    sampled = [ts for ts, _ in points if start <= ts <= end]
    require(
        len(sampled) > 1
        and sampled[0] - start < 2
        and end - sampled[-1] < 2
        and abs(end - points[-1][0]) < 2
        and all(
            start <= row["start"] + epoch < row["end"] + epoch <= end for row in rows
        ),
        "Missing GPU samples inside terminal trace",
    )
    return start - points[0][0], end - points[-1][0]


def block(name, rows, points, checked_at, total, require, guard):
    require(len(rows) == 9 and len({r["policy"] for r in rows}) == 1, name)
    offsets = [r["epoch"] - r["start"] for r in rows]
    spread = max(offsets) - min(offsets)
    require(spread < 0.1, (name, spread))
    start = checked_at.get(rows[0]["case"], rows[0]["start"])
    a = start + median(offsets) - rows[0].get("hint_ms", 0) / 1000
    b = rows[-1]["end"] + median(offsets)
    require(b - a >= total(rows) - 0.001, name)
    energy, extension = integrate(points, a, b)
    require(extension < 1.25, (name, extension))
    raw, _ = integrate(points, a, b, 0)
    late, _ = integrate(points, a, b, 1)
    observed = [r for r in guard if a <= r[0] < b]
    require(not guard or len(observed) > 1, name)
    return {
        "sequence": name,
        "policy": rows[0]["policy"],
        "requests": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "active_s": round(total(rows), 4),
        "elapsed_s": round(b - a, 4),
        "mean_w": round(energy / (b - a), 2),
        "board_kj": round(energy / 1000, 4),
        "peak_fan_pct": max((r[2] for r in observed), default=None),
        "peak_gpu_c": max((r[1] for r in observed), default=None),
        "uncentered_kj": round(raw / 1000, 4),
        "shifted_one_second_kj": round(late / 1000, 4),
        "five_watt_kj": round(5 * (b - a) / 1000, 4),
        "extension_s": round(extension, 4),
        "clock_spread_ms": round(1000 * spread, 3),
    }


def summary(data, groups, total, require):
    from elapsed import read_checks

    cases = [
        ("trio", "switches", "trio/switches.gpu", ["cycle", "cycle", "mixed", "mixed"]),
        ("anchors", "interleaved", "anchors/interleaved.gpu", ["early-projects"] * 2),
        ("anchors", "projects", "anchors/projects.gpu", ["projects"] * 3),
        *(
            (f"during{i}", f"keep{i}", f"during{i}/stage.gpu", [f"keep{i}"] * 2)
            for i in range(2)
        ),
        *(
            (f"spread{i}", f"shift{i}", f"spread{i}/stage.gpu", [f"shift{i}"] * 3)
            for i in range(3)
        ),
    ]
    for worker, stem, file, names in cases:
        if (worker, stem) not in groups:
            continue
        rows = groups[worker, stem]
        series = samples(data / file, require)
        launch = "anchors-reverse" if stem == "projects" else worker
        path = {
            "switches": "trio-verify/ended.csv",
            "interleaved": "anchors/session.csv",
        }.get(stem, launch + "/watch.csv")
        guard = readings(data / path)
        gaps = data / launch / "gaps.txt"
        checks = (
            {r.case: r.start for r in read_checks(gaps, require)}
            if gaps.exists()
            else {}
        )
        for i, name in enumerate(names):
            section = rows[9 * i : 9 * (i + 1)]
            yield block(name, section, series, checks, total, require, guard)
