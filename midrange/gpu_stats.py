"""Offline checks and tables for GPU counters and isolated operations."""

import csv
import itertools
import json
import math
import re
import sys
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import median

from temperatures import Sample

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE.parent / "context"))
from report import require


def check_stop(path, count, cpu, gpu, disk, *, limit=90):
    """Check that the last sample alone crossed the CPU cutoff."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == count, path)
    for i, r in enumerate(rows):
        require(
            0 < float(r["gpu_c"]) < 82
            and 0 < float(r["nvme_c"]) < 70
            and 0 <= float(r["fan_pct"]) <= 100
            and (float(r["gpu_c"]) < 72 or float(r["fan_pct"]) > 0)
            and 0 < float(r["cpu_max_c"]) < 120
            and r["software_thermal_slowdown"]
            == r["hardware_thermal_slowdown"]
            == "Not Active"
            and (float(r["cpu_max_c"]) >= limit) == (i == len(rows) - 1)
            and (not i or r["sampled_at"] > rows[i - 1]["sampled_at"]),
            (path, i),
        )
    require(
        tuple(float(rows[-1][k]) for k in ("cpu_max_c", "gpu_c", "nvme_c"))
        == (cpu, gpu, disk),
        path,
    )


def check_pause(root):
    """Check the CPU reading that fell between combined GPU samples."""
    with (root / "session.csv").open() as f:
        slower = list(csv.DictReader(f))
    with (root / "interval.csv").open() as f:
        faster = list(csv.DictReader(f))
    held = (root / "paused.txt").read_text().strip().split()
    require(held == ["cycle-one-3", "hold", "2026-12-31T04:17:30"], held)
    for series, count in ((slower, 513), (faster, 186)):
        stamps = [datetime.fromisoformat(r["sampled_at"]) for r in series]
        require(
            len(stamps) == count
            and all(
                0 < (b - a).total_seconds() <= 3 for a, b in itertools.pairwise(stamps)
            ),
            root,
        )
    require(
        max(float(r["cpu_max_c"]) for r in slower) == 89.75
        and max(float(r["gpu_c"]) for r in slower) == 74.16
        and max(float(r["nvme_c"]) for r in slower) == 45.85
        and all(
            r["software_thermal_slowdown"]
            == r["hardware_thermal_slowdown"]
            == "Not Active"
            for r in slower
        ),
        root,
    )
    first = next(
        r for r in faster if max(float(r["tctl_c"]), float(r["tccd1_c"])) >= 90
    )
    require(
        held[2] < first["sampled_at"] == "2026-12-31T04:17:35"
        and float(first["tccd1_c"]) == 90.5
        and slower[-1]["sampled_at"] == "2026-12-31T04:17:44"
        and max(float(r["tctl_c"]) for r in faster) == 93.5
        and max(float(r["tccd1_c"]) for r in faster) == 94.25,
        root,
    )


def check_voluntary_stop(root):
    with (root / "interval.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "session.csv").open() as f:
        guard = list(csv.DictReader(f))
    stamps = [datetime.fromisoformat(r["sampled_at"]) for r in rows]
    require(
        len(stamps) == 207
        and all(
            0 < (b - a).total_seconds() <= 3 for a, b in itertools.pairwise(stamps)
        ),
        root,
    )
    peak = max(rows, key=lambda row: float(row["tccd1_c"]))
    require(
        max(float(r["cpu_max_c"]) for r in guard) == 88.75
        and max(float(r["gpu_c"]) for r in guard) == 74.34,
        root,
    )
    require(
        guard[-1]["sampled_at"] == "2026-12-31T05:12:08"
        and peak["sampled_at"] == "2026-12-31T05:13:20"
        and (float(peak["tctl_c"]), float(peak["tccd1_c"]), int(peak["active_workers"]))
        == (91.5, 96.5, 3)
        and max(float(r["tctl_c"]) for r in rows) == 93.875,
        root,
    )


def check_cutoff_attempt(folder, stamps):
    """Retain the failed opening sequence without including it in the trial."""
    from elapsed import read_checks

    with (folder / "host.csv").open() as f:
        host = list(csv.DictReader(f))
    steps = read_checks(folder / "opening-gaps.txt", require)
    partial = list(
        map(json.loads, (folder / "partial-loads.jsonl").read_text().splitlines())
    )
    case, status, start = (folder / "hold.txt").read_text().split()
    manifest = json.loads((HERE / "snapshots/manifests.json").read_text())["byte13"]
    require(
        [r["sampled_at"] for r in host] == [t.isoformat() for t in stamps[:-1]]
        and int(host[-1]["workers"]) > 0
        and (folder / "manifest.txt").read_text().strip() == manifest + "  SHA256SUMS"
        and (folder / "cutoff.txt")
        .read_text()
        .strip()
        .startswith("RuntimeError: CPU at 90°C")
        and status == "hold"
        and datetime.fromisoformat(start) < stamps[-1]
        and len(partial) == 2
        and all(
            r["phase"] == "load" and r["reused"] == 0 and r["correct"] for r in partial
        )
        and [r["case"] for r in partial] + [case] == [s.case for s in steps],
        folder,
    )
    after = job_limits(
        folder / "after-cut.csv",
        stamps[-1].isoformat(),
        (stamps[-1] + timedelta(seconds=30)).isoformat(),
    )
    require(after == [12, 12, 12], "post-stop CI intervals")
    complete = folder.with_name("byte13") / "fallback.trace"
    if complete.exists():
        with complete.open() as f:
            for previous in partial:
                next_run = json.loads(next(f))
                require(
                    all(
                        previous[k] == next_run[k]
                        for k in (
                            "case",
                            "sha256",
                            "size",
                            "input_tokens",
                            "slot",
                            "seed",
                        )
                    ),
                    previous["case"],
                )


def check_chat_cutoff(root, stopped):
    """Keep the two opening reads separate from the complete chat sessions."""
    from elapsed import read_checks
    from growing_trial import logs, plan

    hold, state, stamp = (root / "hold.txt").read_text().split()
    manifest = json.loads((HERE / "snapshots/manifests.json").read_text())[
        "focus-ready"
    ]
    reads = list(
        map(json.loads, (root / "partial-opens.jsonl").read_text().splitlines())
    )
    checks = read_checks(root / "opening-gaps.txt", require)
    require(
        (root / "manifest.txt").read_text().strip() == manifest + "  SHA256SUMS"
        and (hold, state) == ("pair-1-0-2", "hold")
        and datetime.fromisoformat(stamp) < stopped
        and len(reads) == 2
        and [row["case"] for row in reads] + [hold] == [c.case for c in checks],
        root,
    )
    files = logs()
    for i, (r, item) in enumerate(zip(reads, itertools.islice(plan(), 2), strict=True)):
        key, step, kind, reset, prompt, want = item
        require(
            r["case"] == f"pair-1-0-{i}"
            and (r["size"], r["step"], r["kind"], r["reset"])
            == (key, step, kind, reset)
            and r["document"]
            == sha256(files[key][0].removesuffix("\n\n").encode()).hexdigest()
            and r["prompt"] == prompt
            and r["reply"].strip() == r["expected"] == want
            and r["finish"] == "stop"
            and r["reused"] == 0
            and 65000 < r["input"] < 65536,
            r["case"],
        )


def check_replay_cutoff(root, stopped):
    """A complete prefix before an interrupted hold, outside the paired trials."""
    from elapsed import read_checks

    source = (root.parent / "room90/growing/commands.jsonl").read_bytes()
    baseline = list(map(json.loads, source.splitlines()))
    partial = list(
        map(json.loads, (root / "partial-replay.jsonl").read_text().splitlines())
    )
    hold, state, stamp = (root / "hold.txt").read_text().split()
    checks = read_checks(root / "replay-gaps.txt", require)
    require(
        len(baseline) == 34
        and len(partial) == 23
        and (hold, state) == ("pair-1-0-23", "hold")
        and datetime.fromisoformat(stamp) < stopped
        and [r["case"] for r in partial] + [hold] == [c.case for c in checks]
        and (root / "manifest.txt").read_bytes()
        == (root.parent / "fixedbase/manifest.txt").read_bytes(),
        root,
    )
    for item, before in zip(partial, baseline[: len(partial)], strict=True):
        require(
            item["source_sha256"] == sha256(source).hexdigest()
            and all(
                item[k] == before[k]
                for k in ("case", "document", "history", "prompt", "input", "reply")
            )
            and item["actual_reply"] == before["reply"],
            item["case"],
        )


def supervision():
    """Combined foreground sensor samples. The faster host checks are separate."""
    logs = {
        "edge8/sensors.csv": "CPU cutoff",
        "focus8/incomplete.csv": "CPU cutoff",
        "history/truncated.csv": "CPU cutoff",
        "history/retry.csv": "CPU cutoff",
        "history/unprimed.csv": "manual stop",
        "history-opening/firstreads.csv": "manual stop",
        "trio-held/halted.csv": "CPU cutoff",
        "trio-verify/ended.csv": "CPU cutoff",
        "trio/session.csv": "manual stop",
        "anchors/session.csv": "manual stop",
        "spread-unprimed/session.csv": "manual stop",
        "spread-cut/session.csv": "CPU cutoff at 84°C",
        "spread-old/session.csv": "host cutoff between samples",
        "focus/sensors.csv": "complete",
        "focus8/sensors.csv": "complete",
    }
    if (DATA / "byte13-cut/sensors.csv").is_file():
        logs["byte13-cut/sensors.csv"] = "CPU cutoff"
    if (DATA / "arrange-start/sensors.csv").is_file():
        logs["arrange-start/sensors.csv"] = "worker count timeout"
    for path in DATA.glob("*/build-stop.csv"):
        logs[path.relative_to(DATA).as_posix()] = "build arrived"
    for path in DATA.glob("*/watch.csv"):
        logs[path.relative_to(DATA).as_posix()] = (
            "CPU cutoff between samples"
            if (path.parent / "cut/cause.txt").is_file()
            else "complete"
        )
    details = []
    for name, result in logs.items():
        path = DATA / name
        with path.open() as f:
            rows = list(csv.reader(f))[1:]
        stamp = [datetime.fromisoformat(r[0]) for r in rows]
        gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(stamp)]
        require(gaps and min(gaps) > 0, name)
        samples = [Sample(*map(float, x[1:6]), *x[6:]) for x in rows]
        failures = [(i, s.reason()) for i, s in enumerate(samples) if s.reason()]
        if result == "CPU cutoff between samples":
            text = (path.parent / "cut/cause.txt").read_text().strip()
            t, reason = text.split(" ", 1)
            expected_cpu = "90"
            if name == "room88-cut/watch.csv":
                expected_cpu = "90.25"
                check_chat_cutoff(path.parent, datetime.fromisoformat(t))
            elif name == "fixedbase-cut/watch.csv":
                expected_cpu = "90.25"
                check_replay_cutoff(path.parent, datetime.fromisoformat(t))
            require(
                reason == f"CPU at {expected_cpu}°C reached the 90°C test cutoff"
                and 0 <= (datetime.fromisoformat(t) - stamp[-1]).total_seconds() <= 2
                and all(s.gpu < 80 for s in samples)
                and not failures,
                name,
            )
        elif result == "worker count timeout":
            expected = json.loads((HERE / "snapshots/manifests.json").read_text())
            cause = path.with_name("cause.txt").read_text().strip()
            require(
                not failures
                and all(s.gpu < 80 for s in samples)
                and cause
                == "subprocess.TimeoutExpired: Command '['pgrep', '-x', 'Runner.Worker']' timed out after 2 seconds"
                and path.with_name("manifest.txt").read_text().strip()
                == expected["pool90"] + "  SHA256SUMS",
                name,
            )
        elif result == "build arrived":
            text = path.with_name("cause.txt").read_text().strip()
            t = datetime.fromisoformat(text.removesuffix(" build worker started"))
            require(
                text.endswith(" build worker started")
                and 0 <= (t - stamp[-1]).total_seconds() <= 2
                and not failures
                and all(s.cpu < 84 and s.gpu < 80 for s in samples),
                name,
            )
        elif result == "CPU cutoff at 84°C":
            require(
                not failures
                and all(s.gpu < 80 for s in samples)
                and [i for i, s in enumerate(samples) if s.cpu >= 84]
                == [len(samples) - 1],
                name,
            )
        elif result == "CPU cutoff":
            if name == "byte13-cut/sensors.csv":
                check_cutoff_attempt(path.parent, stamp)
            require(
                len(failures) == 1
                and failures[0][0] == len(samples) - 1
                and failures[0][1].startswith("CPU at "),
                name,
            )
        else:
            require(not failures, name)
        details.append(
            {
                "log": name,
                "end": result,
                "from_utc": rows[0][0],
                "through_utc": rows[-1][0],
                "samples": len(rows),
                "max_gap_s": max(gaps),
                **{
                    "peak_" + k: max(getattr(s, k) for s in samples)
                    for k in ("gpu", "cpu", "disk", "power", "fan")
                },
                "gpu_at_cpu_peak": max(samples, key=lambda s: s.cpu).gpu,
                "slowdown_samples": sum(
                    s.software != "Not Active" or s.hardware != "Not Active"
                    for s in samples
                ),
            }
        )
    return sorted(details, key=lambda d: d["from_utc"])


def host_holds(path):
    if not path.is_file():
        return []
    waits = []
    lines = path.read_text().splitlines()
    for a, b in zip(lines[::2], lines[1::2], strict=True):
        case, held, begin = a.split()
        request, submitted, finish, number = b.split()
        length = float(number)
        elapsed = (
            datetime.fromisoformat(finish) - datetime.fromisoformat(begin)
        ).total_seconds()
        require(
            (case, held, submitted) == (request, "hold", "submit")
            and 0 < length < 190
            and abs(elapsed - length) <= 1.05,
            (path, case),
        )
        waits.append(length)
    return waits


def job_limits(path, begin, end, lead=0, cleanup=0):
    """Recorded seconds per CI worker. Parallel intervals may overlap."""
    if not path.is_file():
        return []
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    require(records, path)
    durations = []
    for row in records:
        start = datetime.fromisoformat(row["start_utc"])
        stop = datetime.fromisoformat(row["end_utc"])
        # A worker can exit between the two polls in the same wall-clock
        # second. Count an explicitly recorded subsecond interval once,
        # without inventing a duration shorter than the clock resolution.
        precision = row.get("duration_note", "")
        require(
            datetime.fromisoformat(begin) - timedelta(seconds=lead)
            <= start
            <= stop
            <= datetime.fromisoformat(end) + timedelta(seconds=cleanup)
            and precision == ("under_one_second" if start == stop else "")
            and row["original_us"] == row["restored_us"] == "max"
            and 0 < int(row["quota_us"]) <= 2 * int(row["period_us"]),
            row,
        )
        durations.append(int((stop - start).total_seconds()))
    return durations


def shared_launch(path):
    """Time-align the two samples. Counts do not measure a job's CPU use."""
    interrupted = path.parent.name == "arrange-start"
    filename = "sensors.csv" if interrupted else "watch.csv"
    with path.open() as stream, path.with_name(filename).open() as host:
        rows = list(csv.DictReader(stream))
        sensors = list(csv.DictReader(host))
    if interrupted:
        # The sensor line is written before counting workers. The final
        # timeout produced no count, so keep that line in supervision only.
        require(len(sensors) == len(rows) + 1, path)
        sensors.pop()
    require(len(rows) == len(sensors) > 1, path)
    active = []
    free = []
    loads = []
    for sample, reading in zip(rows, sensors, strict=True):
        count = int(sample["workers"])
        memory = int(sample["available_kib"])
        load = float(sample["load1"])
        require(
            sample["sampled_at"] == reading["sampled_at"]
            and count >= 0
            and memory > 0
            and math.isfinite(load)
            and load >= 0
            and 0 < float(reading["gpu_c"]) < 80,
            path,
        )
        active.append(count)
        free.append(memory)
        loads.append(load)
    holds = host_holds(path.with_name("host-waits.txt"))
    launch_bound = path.parent.name in {
        "focus-mixed",
        "pool88",
        "pool90",
        "recheck",
        "signature",
        "arrange",
        "joined",
        "arrange-start",
        "head2",
        "laststep",
        "room90",
        "room88",
        "room88-cut",
        "roomstep",
        "follow90",
        "turn90",
        "prior90",
        "alignend",
        "alignsafe",
        "alignkey",
        "alignwrite",
        "return90",
        "return91",
        "turn91",
        "fixedbase",
        "fixedfile",
        "fixedturn",
        "output8",
        "offset16",
        "offset32",
        "offset64",
        "span8",
    }
    limits = job_limits(
        path.with_name("quotas.csv"),
        rows[0]["sampled_at"],
        rows[-1]["sampled_at"],
        # A launch-bound limit can cover initial cooling and shutdown of the
        # same foreground command outside its combined sensor readings.
        lead=30 if launch_bound or path.parent.name == "byte13" else 0,
        cleanup=12 if launch_bound else 0,
    )
    return {
        "launch": path.parent.name,
        "samples": len(active),
        "with_runner": sum(n > 0 for n in active),
        "max_runners": max(active),
        "min_available_mib": min(free) // 1024,
        "peak_load1": round(max(loads), 2),
        "host_pauses": len(holds),
        "host_pauses_s": round(sum(holds), 3),
        "ci_limits": len(limits),
        "ci_worker_seconds_limited": sum(limits),
    }


def gpu_file(p):
    with p.open() as f:
        records = list(csv.reader(f))[1:]
    require(records and all(len(r) == 8 for r in records), p)
    return {
        "profile": p.parent.name,
        "run": p.stem,
        "samples": len(records),
        "peak_mib": max(int(r[1]) for r in records),
        "min_free_mib": min(int(r[2]) for r in records),
        "max_c": max(float(r[3]) for r in records),
        "peak_w": max(float(r[4]) for r in records),
        "thermal_slowdown_samples": sum(r[7].strip() != "Not Active" for r in records),
    }


def terminal_environment(name):
    root = DATA / name
    with (root / "sensors.csv").open() as f:
        readings = list(csv.reader(f))[1:]
    samples = []
    times = []
    for fields in readings:
        stamp, *values = fields
        times.append(datetime.fromisoformat(stamp))
        row = Sample(*map(float, values[:5]), *values[5:])
        require(not row.reason(), (name, stamp, row.reason()))
        samples.append(row)
    require(len(times) > 1, name)
    gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(times)]
    require(min(gaps) > 0, name)
    lines = (root / "start.txt").read_text().splitlines()
    require(
        len(lines) == 4 and "131,072" in lines[0] and "0.0 MiB used" in lines[1], name
    )
    match = re.fullmatch(
        r"API startup ([0-9.]+) s, generation warmup ([0-9.]+) s\.", lines[-1]
    )
    require(match is not None, name)
    return {
        "profile": name,
        "api_s": match[1],
        "warmup_s": match[2],
        "samples": len(samples),
        "max_gap_s": max(gaps),
        **{
            "peak_" + key: max(getattr(row, key) for row in samples)
            for key in ("gpu", "cpu", "disk", "fan", "power")
        },
    }


def startup():
    starts = json.loads((DATA / "starts.json").read_text())
    for profile, headers in starts.items():
        boot = re.fullmatch(
            r"API startup ([0-9.]+) s, generation warmup ([0-9.]+) s\.",
            headers[-1],
        )
        require(boot is not None, profile)
        yield profile, boot[1], boot[2]


def capacities():
    records = json.loads((DATA / "cache_size.json").read_text())
    starts = {p: (api, warm) for p, api, warm in startup()}
    for profile, line in records.items():
        match = re.fullmatch(
            r"GPU KV cache size: ([0-9,]+) tokens, Maximum concurrency for 131,072 tokens per request: ([0-9.]+)x",
            line,
        )
        require(match is not None, profile)
        tokens = int(match[1].replace(",", ""))
        require(round(tokens / 131072, 2) == float(match[2]), profile)
        # Both archive orders have the same input fixture. They ran on
        # distinct builds, so keep their startup and memory samples apart.
        if profile == "anchors-reverse":
            files = (DATA / "anchors").glob("projects.gpu")
        elif profile == "anchors":
            files = (DATA / "anchors").glob("interleaved.gpu")
        else:
            files = (DATA / profile).glob("*.gpu")
        runs = [gpu_file(f) for f in sorted(files)]
        if not runs:
            continue
        api, warm = starts[profile]
        yield {
            "profile": profile,
            "tokens": tokens,
            "max_length": 131072,
            "startup_s": api,
            "warmup_s": warm,
            "peak_mib": max(x["peak_mib"] for x in runs),
            "min_free_mib": min(x["min_free_mib"] for x in runs),
            "max_c": max(x["max_c"] for x in runs),
            "thermal_slowdown_samples": sum(
                x["thermal_slowdown_samples"] for x in runs
            ),
        }


def kernels():
    rows = list(map(json.loads, (DATA / "wide/micro.trace").read_text().splitlines()))
    require(len(rows) == 12, "kernel sweep")
    for r in rows:
        require(0 <= r["relative"] < 0.02 and 0 <= r["max_abs"] < 0.01, r["kind"])
        if r["kind"] == "prefill":
            require(r["relative"] == 0 and r["max_abs"] == 0, r)
        else:
            for k, key in (("stock", "old_us"), ("tuned", "new_us")):
                require(median(r[k]) == r[key] and len(r[k]) == 11, key)
        yield {
            "kind": r["kind"],
            "tokens": r["size"],
            "queries": r["query"],
            "stock_us": round(r["old_us"], 3) if "old_us" in r else "",
            "wide_us": round(r["new_us"], 3) if "new_us" in r else "",
            "relative_norm": round(r["relative"], 8),
            "max_abs": r["max_abs"],
        }


def components():
    path = DATA / "wide/components.trace"
    records = list(map(json.loads, path.read_text().splitlines()))
    require(len(records) == 16, path)
    for row in records:
        linear = row["kind"] == "linear"
        baseline, alternative = ("marlin", "unpack") if linear else ("paged", "staged")
        for key in (baseline, alternative, "dense"):
            samples = row["ms"][key]
            require(len(samples) == (11 if linear else 7), row["kind"])
            require(0 < min(samples) and median(samples) == row["median"][key], key)
            require(0 <= row["error"][key] < 0.01, key)
        timing = row["median"]
        yield {
            "experiment": row["kind"],
            "tokens": row.get("tokens", ""),
            "rows": row["m"] if linear else row["queries"],
            "input_channels": row.get("k", ""),
            "output_channels": row.get("n", ""),
            "reference_ms": round(timing[baseline], 4),
            "including_staging_ms": round(timing[alternative], 4),
            "already_staged_ms": round(timing["dense"], 4),
            "relative_error": round(row["error"][alternative], 8),
        }


def grouped_heads(folder):
    """Verify the isolated BF16 prefill comparison, including the paired order."""
    hashes = json.loads((HERE / "snapshots/manifests.json").read_text())
    script = sha256((HERE / "head_trial.py").read_bytes()).hexdigest()
    module = sha256((HERE / "head_prefill.py").read_bytes()).hexdigest()
    require(
        (folder / "source.check").read_text().splitlines()
        == [
            f"{script}  ../probe/head_trial.py",
            f"{hashes['pool90']}  ../pool90/SHA256SUMS",
        ],
        folder,
    )
    shapes = [
        (4032, 4032, 4032),
        (32768, 32768, 4032),
        (48925, 48925, 2304),
        (65536, 65536, 4032),
        (65536, 48925, 4032),
        (65427, 65421, 1024),
    ]
    lines = (folder / "heads.check").read_text().splitlines()
    for shape, line in zip(shapes, lines, strict=True):
        obj = json.loads(line)
        trials = obj["trials_ms"]
        require(
            tuple(obj["shape"]) == shape
            and obj["source_sha256"] == module
            and obj["exact"] is True
            and obj["checked_heads"] == 4
            and len(trials) == 9,
            shape,
        )
        for row in trials:
            require(
                sorted(k for k, ms in row) == [1, 2, 4]
                and all(0 < ms < 1000 for _, ms in row),
                shape,
            )
        for position in range(3):
            require(
                sorted(row[position][0] for row in trials)
                == [1, 1, 1, 2, 2, 2, 4, 4, 4],
                shape,
            )
        base = [dict(row)[4] for row in trials]
        for heads in (4, 2, 1):
            arm = [dict(row)[heads] for row in trials]
            yield {
                "limit": shape[0],
                "tokens": shape[1],
                "queries": shape[2],
                "kv_heads_per_call": heads,
                "workspace_mib": heads * 64,
                "repeats": len(trials),
                "exact": 1,
                "median_ms": round(median(arm), 4),
                "median_change_pct": round(
                    median(100 * (a / b - 1) for a, b in zip(arm, base, strict=True)),
                    3,
                ),
            }


def wide_source(folder):
    script = (HERE / "wide_trial.py").read_bytes()
    hashes = json.loads((HERE / "snapshots/manifests.json").read_text())
    require(
        (folder / "source.check").read_text().splitlines()
        == [
            f"{sha256(script).hexdigest()}  ../probe/wide_trial.py",
            f"{hashes['steady13']}  ../steady13/SHA256SUMS",
        ],
        folder,
    )


def launches(short=False, cache=False, wider=False):
    """One fixed launch per width, compared to the existing BF16 path."""
    path = DATA / ("recent/short.check" if short else "wide/launch.check")
    if cache:
        path = DATA / "wide/cache.check"
    if wider:
        path = DATA / "widetile/tiles.check"
        wide_source(path.parent)
    items = list(map(json.loads, path.read_text().splitlines()))
    sizes = (1536, 32768, 49187, 65536)
    widths = (16, 32, 42, 63, 64, 65, 88, 128) if short else (3, 4, 5, 7, 8, 9)
    if wider:
        widths = (8, 10, 12, 14)
    require(
        [(r["size"], r["query"]) for r in items]
        == [(n, q) for n in sizes for q in widths],
        path,
    )
    for q in widths:
        rows = [x for x in items if x["query"] == q]
        targets = set(rows[0]["median"])
        require("present" in targets, q)
        for item in rows:
            require(
                targets
                == item["times"].keys()
                == item["median"].keys()
                == item["errors"].keys(),
                q,
            )
            require(not (targets & set(item["unavailable"])), q)
            if wider:
                possible = {
                    f"{fmt}-{tile}-{s}"
                    for fmt in ("bf16", "int8")
                    for tile in (
                        "32-32-4-2",
                        "32-64-4-2",
                        "64-32-4-2",
                        "64-32-8-2",
                        "64-64-4-2",
                        "64-64-4-1",
                    )
                    for s in (16, 32, 64)
                }
                require(
                    targets | set(item["unavailable"]) == possible | {"present"}
                    and item["errors"]["present"] == {"relative": 0.0, "max_abs": 0.0}
                    and all(
                        any(k.startswith(fmt + "-") for k in targets)
                        for fmt in ("bf16", "int8")
                    ),
                    q,
                )
            if cache:
                names = {
                    key.removeprefix("inline-")
                    for key in targets
                    if key.startswith("inline-")
                }
                require(names and len(targets) == 2 * len(names) + 1, q)
                for label in names:
                    require(
                        item["errors"]["inline-" + label]
                        == item["errors"]["planes-" + label],
                        (q, label),
                    )
            for k in targets:
                values = item["times"][k]
                error = item["errors"][k]
                require(
                    len(values) == (7 if short else 11)
                    and min(values) > 0
                    and median(values) == item["median"][k],
                    k,
                )
                require(
                    0 <= error["relative"] < 0.02 and 0 <= error["max_abs"] < 0.01, k
                )
        baseline = [r["median"]["present"] for r in rows]
        for key in sorted(targets):
            times = [r["median"][key] for r in rows]
            yield {
                "query": q,
                "launch": key,
                **{f"us_{n}": round(t, 3) for n, t in zip(sizes, times, strict=True)},
                "long_saved_pct": round(
                    100 * (1 - sum(times[1:]) / sum(baseline[1:])), 3
                ),
                "worst_long_saved_pct": round(
                    100
                    * min(
                        1 - t / b for t, b in zip(times[1:], baseline[1:], strict=True)
                    ),
                    3,
                ),
                "short_saved_pct": round(100 * (1 - times[0] / baseline[0]), 3),
                "worst_relative": round(
                    max(r["errors"][key]["relative"] for r in rows), 8
                ),
            }


def byte_checks(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    sizes = (16384, 32948, 49187, 65536, 67584, 131072)
    widths = (3, 4, 5, 7, 8, 9, 10, 16, 32, 63, 64, 65, 80, 127, 128, 129, 513, 3456)
    require(
        [(r["size"], r["query"], r["maximum"], r["split"]) for r in rows]
        == [
            (
                n,
                q,
                min(67584, n + 91) if i % 2 and n <= 67584 else n,
                q <= 9 or (q <= 128 and n <= 67584),
            )
            for n in sizes
            for i, q in enumerate(widths)
        ],
        "INT8 query coverage",
    )
    for r in rows:
        require(0 <= r["relative"] < 0.02 and 0 <= r["max_abs"] < 0.01, r)
    return rows


def follow_checks(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    sizes = (16384, 32883, 49187, 65536, 67584)
    counts = (10, 11, 16, 17, 31, 32, 42, 47, 48, 49, 63, 64, 65, 81, 105, 127, 128)
    require(
        [(x["size"], x["query"], x["maximum"]) for x in rows]
        == [
            (n, q, min(67584, n + 121) if i % 2 else n)
            for n in sizes
            for i, q in enumerate(counts)
        ],
        path,
    )
    for n in sizes:
        group = [r for r in rows if r["size"] == n]
        for x in group:
            require(0 <= x["relative"] < 0.02 and 0 <= x["max_abs"] < 0.01, x)
        yield {
            "size": n,
            "shapes": len(group),
            "padded_upper_bound": sum(x["maximum"] > n for x in group),
            "worst_relative": round(max(x["relative"] for x in group), 8),
            "max_abs": max(x["max_abs"] for x in group),
        }


def staging_checks(path):
    checks = list(map(json.loads, path.read_text().splitlines()))
    require(
        [(r["maximum"], r["length"], r["query"]) for r in checks]
        == [
            (65536, 65536, 4032),
            (32768, 32768, 2304),
            (65536, 48925, 4032),
            (4032, 4032, 4032),
            (65427, 65421, 1024),
        ],
        "Unexpected attention workspace dimensions",
    )
    for r in checks:
        require(r["copy"] is True and r["untouched"] is True, r)
        require(0 <= r["relative"] <= 0.005, r)
    return checks


def prefill_variants(path):
    head, *rows = map(json.loads, path.read_text().splitlines())
    require(
        head["seed"] == 937128
        and head["rounds"] == 9
        and head["packages"]["vllm"].split("+")[0] == "0.36.0",
        head,
    )
    shapes = (
        (4032, 4032),
        (16384, 4032),
        (32768, 4032),
        (48925, 2304),
        (65536, 4032),
        (65536, 1024),
    )
    methods = ("vllm", "vllm_heads", "flashinfer", "flashinfer_heads", "cudnn_heads")
    require(len(rows) == len(shapes) * len(methods), path)
    for length, query in shapes:
        scans = {
            r["method"]: r for r in rows if (r["length"], r["query"]) == (length, query)
        }
        require(set(scans) == set(methods), path)
        baseline = median(scans["vllm"]["times"])
        for name in methods:
            row = scans[name]
            bad = row.get("unavailable")
            if not bad:
                times = row["times"]
                require(
                    len(times) == head["rounds"] and all(0 < t < 2000 for t in times),
                    row,
                )
                require(0 <= row["relative"] < 0.01 and row["maximum"] >= 0, row)
                if name == "vllm":
                    require(row["relative"] == row["maximum"] == 0, row)
                ms = median(times)
            yield {
                "length": length,
                "queries": query,
                "method": name,
                "observations": 0 if bad else len(times),
                "median_ms": "" if bad else round(ms, 4),
                "change_pct": "" if bad else round(100 * (ms / baseline - 1), 3),
                "relative_error": "" if bad else round(row["relative"], 8),
                "max_error": "" if bad else round(row["maximum"], 8),
                "unavailable": bad or "",
            }


def session_power():
    """Compare whole board traces, including intervals outside the client clock."""
    import board

    schedules = (
        (
            "switch",
            "mixed",
            48,
            ("focus-mixed", "pool88", "pool90", "laststep", "head2"),
        ),
        ("rotated", "varied", 16, ("pool88", "pool90", "laststep")),
        ("alignment", "chat", 20, ("alignend", "alignsafe", "alignkey", "alignwrite")),
        ("returning", "chat", 40, ("return90", "return91", "turn91")),
        (
            "growing",
            "chat",
            34,
            (
                "room90",
                "room88",
                "roomstep",
                "follow90",
                "turn90",
                "prior90",
                "fixedbase",
                "fixedfile",
                "fixedturn",
            ),
        ),
    )
    for schedule, run, expected, profiles in schedules:
        for profile in profiles:
            p = DATA / profile / schedule
            path = p / "stage.gpu"
            if not path.exists():
                continue
            source = p.parent / (run + ".gpu")
            require(path.read_bytes() == source.read_bytes(), path)
            rows = list(
                map(json.loads, (p / "commands.jsonl").read_text().splitlines())
            )
            points = board.samples(path, require)
            start, end = points[0][0], points[-1][0]
            span = end - start
            opening = rows[0]
            if schedule in ("growing", "alignment", "returning"):
                before = opening["start"] - opening["checks_s"]
                wall = sum(row["end"] - row["start"] for row in rows)
                clock = sum(row["client_s"] for row in rows)
            else:
                before = opening["checked"]
                wall = clock = sum(row["end"] - row["begin"] for row in rows)
            elapsed = rows[-1]["end"] - before
            pre = post = 0.0
            if schedule in ("alignment", "returning"):
                pre, post = board.chat_window(rows, points, require)
            require(
                len(rows) == expected
                and 0 < clock <= wall <= elapsed
                and abs(elapsed - (span - pre + post)) < 2,
                path,
            )
            joules, extension = board.integrate(points, start, end, lag=0)
            left = sum(a[1] * (b[0] - a[0]) for a, b in itertools.pairwise(points))
            right = sum(b[1] * (b[0] - a[0]) for a, b in itertools.pairwise(points))
            require(
                not extension and math.isclose(joules, (left + right) / 2),
                path,
            )
            yield {
                "schedule": schedule,
                "profile": profile,
                "commands": len(rows),
                "client_s": round(clock, 4),
                "elapsed_s": round(elapsed, 4),
                "samples": len(points),
                "sampled_s": round(span, 4),
                "board_kj": round(joules / 1000, 4),
                "board_wh": round(joules / 3600, 4),
                "mean_w": round(joules / span, 2),
                "left_wh": round(left / 3600, 4),
                "right_wh": round(right / 3600, 4),
            }


def tables(hardware, attention, csv_file):
    trial = DATA / "dense-timing/dense.check"
    if trial.is_file():
        csv_file(attention / "dense_attention.csv", prefill_variants(trial))
    csv_file(hardware / "capacity.csv", capacities())
    csv_file(hardware / "session_power.csv", session_power())
    csv_file(hardware / "supervision.csv", supervision())
    shared = sorted(
        (*DATA.glob("*/shared.csv"), *DATA.glob("arrange-start/workers.csv"))
    )
    if shared:
        csv_file(hardware / "shared_host.csv", [shared_launch(p) for p in shared])
    csv_file(hardware / "gpu.csv", (gpu_file(p) for p in sorted(DATA.glob("*/*.gpu"))))
    csv_file(attention / "kernels.csv", kernels())
    csv_file(attention / "components.csv", components())
    if (DATA / "wide/launch.check").is_file():
        csv_file(attention / "launches.csv", launches())
    if (DATA / "heads/heads.check").is_file():
        csv_file(attention / "head_prefill.csv", grouped_heads(DATA / "heads"))
    if (DATA / "widetile/tiles.check").is_file():
        csv_file(attention / "wide_queries.csv", launches(wider=True))
    if (DATA / "wide/cache.check").is_file():
        csv_file(attention / "cache_reads.csv", launches(cache=True))
    if (DATA / "wide/write.check").is_file():
        checks = list(
            map(json.loads, (DATA / "wide/write.check").read_text().splitlines())
        )
        require(
            checks
            == [
                {"order": order, "padding": pad, "writes": 4, "copy": True}
                for order in ("HND", "NHD")
                for pad in (0, 16384)
            ],
            "INT8 page writes",
        )
        csv_file(attention / "cache_writes.csv", checks)
    if (DATA / "recent/short.check").is_file():
        csv_file(attention / "short_queries.csv", launches(short=True))
    path = DATA / "followup/bounds.check"
    precision = DATA / "int8/precision.check"
    if precision.is_file():
        csv_file(attention / "precision.csv", byte_checks(precision))
    if path.exists():
        csv_file(attention / "follow_checks.csv", follow_checks(path))
