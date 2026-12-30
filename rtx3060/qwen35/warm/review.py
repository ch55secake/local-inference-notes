"""Verify the measurements and rebuild all tables with Python 3.10+."""

import csv
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from run import MODES, repeated, suite
from tasks import check, tests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def emit(filename, results):
    if not results:
        return
    with (ROOT / filename).open("w", newline="") as fp:
        output = csv.DictWriter(fp, list(results[0]))
        output.writeheader()
        output.writerows(results)


def quantile(values, q):
    return sorted(values)[max(math.ceil(len(values) * q) - 1, 0)]


def seconds(rows):
    return sum(r["e2e_ms"] for r in rows) / 1000


def generated(rows):
    return sum(r["generated"] for r in rows)


def stream(rows):
    tokens = sum(r["chunks"][-1][1] - r["chunks"][0][1] for r in rows)
    ms = sum(r["chunks"][-1][0] - r["chunks"][0][0] for r in rows)
    return tokens * 1000 / ms if ms else None


def label(row, name):
    if "mode" in row:
        return row["mode"]
    if row["temperature"] == 0:
        return "g"
    return "q" if row.get("quick") or name == "qs4agrid" else "b"


def read_all():
    groups = defaultdict(list)
    prompts = {
        kind: {k: (text, seed, cap) for k, text, seed, cap in suite(kind)}
        for kind in (
            "five",
            "last",
            "seed",
            "short",
            "longcap",
            "new",
            "final",
            "sweep",
            "pilot",
            "blind",
        )
    }
    checks = list(tests())
    for path in sorted(DATA.glob("*.jsonl")):
        key = path.stem
        for x in lines(path):
            mode = label(x, key)
            quick, temp, extra = MODES[mode]
            if "mode" in x:
                assert (x["quick"], x["temperature"], x["params"]) == (
                    quick,
                    temp,
                    extra,
                ), x["tag"]
            if "messages" in x:
                x["prompt"] = x["messages"][0]["content"]
            if key in ("qs4ajoint", "qs4atrace"):
                x["suite"] = "final"
            if "suite" in x:
                text, seed, cap = prompts[x["suite"]][x["case"]]
                assert (text, seed) == (x["prompt"], x["seed"]), (key, x["case"])
                assert cap == x["limit"] or key.endswith(("measure", "cap")), (
                    path,
                    cap,
                    x["limit"],
                )
            elif "correct" in x:
                task, text, expected = checks[int(x["case"])]
                assert (x["task"], x["prompt"], x["target"]) == (task, text, expected)
                assert x["seed"] == 44201 + int(x["case"])
                assert x["correct"] == (
                    check(x["reply"], expected) and x["finish"] == "stop"
                )
                x["suite"] = "tasks"
            else:
                x["case"] = x["tag"]
                x["suite"] = "probe"
            x["mode"] = mode
            assert x.get("isolated", True)
            counts = x.get("counts", {})
            if counts:
                assert counts["request_prefill_time_seconds_count"] == 1
            assert x["generated"] == x["chunks"][-1][1] > 0
            assert x["chunks"][0][0] == x["first_token_ms"]
            assert x["visible_chunks_ms"][0] == x["visible_ms"] > 0
            assert x["visible_chunks_ms"][-1] <= x["e2e_ms"]
            assert all(a[1] < b[1] and a[0] <= b[0] for a, b in pairwise(x["chunks"]))
            assert x["finish"] in ("stop", "length")
            if x["finish"] == "length":
                assert x["generated"] == x["limit"]
            dup, mx = repeated(x["reply"])
            assert x.get("dup12", dup) == dup and x.get("repeats", mx) == mx
            gaps = [b - a for a, b in pairwise(x["visible_chunks_ms"])]
            x.update(
                dup12=dup,
                repeats=mx,
                gapmax=max(gaps, default=0),
                pauses=sum(t > 100 for t in gaps),
            )
            groups[key, mode].append(x)
    return groups


def summarize(groups):
    requests = []
    overview = []
    checks = []
    for (source, mode), rows in sorted(groups.items()):
        suite_name = rows[0]["suite"]
        assert len({x["case"] for x in rows}) == len(rows)
        info = {"source": source, "suite": suite_name, "mode": mode}
        if suite_name == "tasks":
            assert len(rows) == 30
            checks.append(
                {
                    **info,
                    "correct": sum(x["correct"] for x in rows),
                    "n": len(rows),
                    **{
                        t: sum(x["correct"] for x in rows if x["task"] == t)
                        for t in sorted({r["task"] for r in rows})
                    },
                }
            )
        for x in rows:
            counts = x.get("counts", {})
            requests.append(
                {
                    **info,
                    "case": x["case"],
                    "seed": x["seed"],
                    "input": x["input_tokens"],
                    "cap": x["limit"],
                    "finish": x["finish"],
                    "tokens": x["generated"],
                    "seconds": round(x["e2e_ms"] / 1e3, 5),
                    "tps": round(1000 * x["generated"] / x["e2e_ms"], 2),
                    "stream_tps": round(x["decode_tps"] or 0, 2),
                    "first_token_ms": x["first_token_ms"],
                    "first_text_ms": x["visible_ms"],
                    "prefill_ms": round(
                        1000 * counts["request_prefill_time_seconds_sum"], 4
                    )
                    if counts
                    else "",
                    "queue_ms": round(
                        1000 * counts["request_queue_time_seconds_sum"], 5
                    )
                    if counts
                    else "",
                    "max_gap_ms": round(x["gapmax"], 3),
                    "dup12": x["dup12"],
                    "highest_count": x["repeats"],
                    "io_stall_ms": x["proc"]["io_stall_us"] / 1000
                    if "proc" in x
                    else "",
                    "correct": x.get("correct", ""),
                }
            )
        tok = generated(rows)
        sec = seconds(rows)
        drafts = sum(r.get("counts", {}).get("drafts", 0) for r in rows)
        visible = [x["visible_ms"] for x in rows]
        overview.append(
            {
                **info,
                "n": len(rows),
                "stopped": sum(x["finish"] == "stop" for x in rows),
                "tokens": tok,
                "seconds": round(sec, 4),
                "tps": round(tok / sec, 3),
                "pooled_stream_tps": round(stream(rows) or 0, 3),
                "median_first_token_ms": round(
                    median(x["first_token_ms"] for x in rows), 2
                ),
                "median_first_text_ms": round(median(visible), 2),
                "p95_first_text_ms": round(quantile(visible, 0.95), 2),
                "max_first_text_ms": round(max(visible), 2),
                "worst_gap_ms": round(max(x["gapmax"] for x in rows), 2),
                "pauses_over_100_ms": sum(x["pauses"] for x in rows),
                "drafts": int(drafts),
                "tokens_per_draft_step": round(tok / drafts, 4) if drafts else "",
                "mean_dup12": round(mean(x["dup12"] for x in rows), 5),
                "worst_dup12": max(x["dup12"] for x in rows),
                "highest_count": max(x["repeats"] for x in rows),
            }
        )
    emit("summary.csv", overview)
    emit("requests.csv", requests)
    emit("checks.csv", checks)
    return overview


def compare(groups):
    results = []
    for a, b in [
        ("wbfix", "wcfix"),
        ("wbshort", "wcshort"),
        ("wbstrict", "wcstrict"),
        ("oldfix", "wcfix"),
        ("wsfix", "wcfix"),
        ("wsstrict", "wcstrict"),
        ("wsstrict", "wxstrict"),
        ("wsblind", "wxblind"),
        ("wsfive", "wxfive"),
        ("wzfive", "wsfive"),
        ("wzfive", "wxfive"),
        ("wzfive", "fiveold"),
    ]:
        for mode in "gbqvij":
            if (a, mode) not in groups or (b, mode) not in groups:
                continue
            x, y = groups[a, mode], groups[b, mode]
            assert [(r["case"], r["prompt"], r["seed"], r["limit"]) for r in x] == [
                (r["case"], r["prompt"], r["seed"], r["limit"]) for r in y
            ]
            identical = [
                (i, j)
                for i, j in zip(x, y, strict=True)
                if i["reply"] == j["reply"] and i["finish"] == j["finish"]
            ]
            results.append(
                {
                    "left": a,
                    "right": b,
                    "mode": mode,
                    "n": len(x),
                    "identical": len(identical),
                    "left_s": round(seconds(x), 4),
                    "right_s": round(seconds(y), 4),
                    "left_faster": sum(
                        i["e2e_ms"] < j["e2e_ms"] for i, j in zip(x, y, strict=True)
                    ),
                    "left_identical_s": round(seconds([i for i, j in identical]), 4),
                    "right_identical_s": round(seconds([j for i, j in identical]), 4),
                }
            )
    emit("paired.csv", results)


def comparison(groups):
    items = []
    for mode in "bvq":
        if not all(
            (name + kind, mode) in groups
            for name in ("ws", "wx")
            for kind in ("blind", "strict")
        ):
            continue
        before, after = [
            groups[name + "blind", mode] + groups[name + "strict", mode]
            for name in ("wx", "ws")
        ]
        pairs = list(zip(before, after, strict=True))
        assert len(pairs) == 30
        assert all(
            (a["prompt"], a["seed"], a["limit"]) == (b["prompt"], b["seed"], b["limit"])
            for a, b in pairs
        )
        r1 = generated(before) / seconds(before)
        r2 = generated(after) / seconds(after)
        items.append(
            {
                "mode": mode,
                "n": len(pairs),
                "swift_tokens": generated(before),
                "sprint_tokens": generated(after),
                "swift_s": round(seconds(before), 4),
                "sprint_s": round(seconds(after), 4),
                "swift_tps": round(r1, 2),
                "sprint_tps": round(r2, 2),
                "rate_increase_pct": round(100 * (r2 / r1 - 1), 2),
                "seconds_saved_pct": round(
                    100 * (1 - seconds(after) / seconds(before)), 2
                ),
                "sprint_finished_sooner": sum(
                    b["e2e_ms"] < a["e2e_ms"] for a, b in pairs
                ),
                "identical": sum(a["reply"] == b["reply"] for a, b in pairs),
                "swift_median_text_ms": round(
                    median(r["visible_ms"] for r in before), 2
                ),
                "sprint_median_text_ms": round(
                    median(r["visible_ms"] for r in after), 2
                ),
            }
        )
    emit("combined.csv", items)


def disk_report(device, data):
    tag = device.stem.removesuffix("disk")
    begin = data[0]["api"]["born"]
    samples = lines(device)
    assert samples and all(x["s"] > 0 for x in samples)
    assert all(a["t"] < b["t"] for a, b in pairwise(samples))

    def weighted(value, weight="s"):
        total = sum(r[weight] for r in samples)
        return (
            round(
                sum(r[value] * r[weight] for r in samples if r[weight]) / total,
                3,
            )
            if total
            else ""
        )

    return {
        "server": tag,
        "first_offset_s": round(
            samples[0]["t"] - samples[0]["s"] - data[0]["t"] + data[0]["mono"] - begin,
            2,
        ),
        "observed_s": round(sum(x["s"] for x in samples), 2),
        "busy_pct": weighted("busy_pct"),
        "read_mib_sec": weighted("read_mib_sec"),
        "write_mib_sec": weighted("write_mib_sec"),
        "read_ms": weighted("read_ms", "reads"),
        "write_ms": weighted("write_ms", "writes"),
        "max_interval_read_ms": max(
            (r["read_ms"] for r in samples if r["reads"]), default=""
        ),
    }


def startup():
    starts = []
    phases = []
    drive = []
    for p in sorted(DATA.glob("*.startup")):
        tag = p.stem
        data = lines(p)
        assert data[-1]["phase"] == "ready"
        begin = data[0]["api"]["born"]
        previous = begin
        pressure = 0
        stage = ""
        for row in data:
            if not row.get("phase") or row.get("phase") == stage:
                continue
            stage = row["phase"]
            phases.append(
                {
                    "server": tag,
                    "observed_event": stage,
                    "seconds_from_birth": round(row["mono"] - begin, 3),
                    "interval_s": round(row["mono"] - previous, 3),
                    "interval_io_stall_s": round((row["io"] - pressure) / 1e6, 3),
                    "host_dirty_mib": round(row["Dirty"] / 1024, 1),
                }
            )
            previous = row["mono"]
            pressure = row["io"]
        device = p.with_name(tag + "disk.report")
        if device.is_file():
            drive.append(disk_report(device, data))
        path = p.with_suffix(".warm")
        prepared = json.loads(path.read_text()) if path.exists() else {}
        if prepared:
            assert prepared["phase"] == "ready" and all(
                x["tokens"] >= 2 for x in prepared["probes"]
            )
        power = [
            s.split(", ")
            for s in p.with_suffix(".power").read_text().splitlines()
            if len(s.split(", ")) == 7
        ]
        high = max(x["high"] or 0 for x in data)
        starts.append(
            {
                "server": tag,
                "config": p.with_suffix(".meta")
                .read_text()
                .strip()
                .rsplit(" ", 1)[0]
                .strip(),
                "boot_poll_s": round(data[-1]["mono"] - data[0]["api"]["born"], 3),
                "health_s": prepared.get("health_s", ""),
                "warm_s": prepared.get("warm_s", ""),
                "probes": len(prepared.get("probes", [])),
                "io_stall_s": round(data[-1]["io"] / 1e6, 3),
                "available_initial_gib": round(data[0]["MemAvailable"] / 2**20, 2),
                "ram_peak_gib": round(max(x["peak"] for x in data) / 2**30, 2),
                "high_gib": high / 2**30,
                "soft_limit_events": data[-1]["high_events"],
                "max_swap_mib": max(x["swap.current"] for x in data) / 2**20,
                "vram_peak_mib": max(int(x[3]) for x in power),
                "temp_max_c": max(float(x[4]) for x in power),
                "thermal_samples": sum(x[6] == "Active" for x in power),
                "samples": len(power),
            }
        )
    emit("startup.csv", starts)
    emit("phases.csv", phases)
    emit("disk.csv", drive)


def audit():
    records = lines(DATA / "wd.trace")
    data = []
    for variant in records[0]:
        top, hit, tv = zip(*(row for step in records for row in step[variant]))
        assert all(
            m in (0, 1) and 0 <= h <= 20 and 0 <= d <= 1
            for m, h, d in zip(top, hit, tv)
        )
        data.append(
            {
                "variant": variant,
                "states": len(top),
                "top1_diff": int(len(top) - sum(top)),
                "top20_overlap": round(mean(hit) / 20, 7),
                "mean_tv": round(mean(tv), 7),
                "p95_tv": round(quantile(tv, 0.95), 7),
                "max_tv": round(max(tv), 7),
            }
        )
    emit("scores.csv", data)


def clients():
    rows = []
    for f in sorted(DATA.glob("*.cli")):
        for r in lines(f):
            d = r.copy()
            del d["reply"], d["stderr"]
            assert (r["dup12"], r["repeats"]) == repeated(r["reply"])
            d["flags"] = " ".join(d["flags"])
            rows.append({"source": f.stem, **d})
    emit("client.csv", rows)


def commands():
    rows = []
    for suffix in ("wall", "interactive"):
        for path in sorted(DATA.glob("*" + suffix + ".report")):
            for i, x in enumerate(lines(path)):
                assert x["first_wall_ms"] > 0 and x["first_request_ms"] > 0
                assert x["first_wall_ms"] < x["wall_s"] * 1000
                rows.append(
                    {
                        "server": path.stem.removesuffix(suffix),
                        "client": suffix,
                        "row": i + 1,
                        "flags": " ".join(x["flags"]) or "normal",
                        "init_ms": round(x["init_ms"], 2) if "init_ms" in x else "",
                        "first_wall_ms": round(x["first_wall_ms"], 3),
                        "first_http_ms": x["first_request_ms"],
                        "wall_s": round(x["wall_s"], 5),
                        "http_s": x["seconds"],
                        "tokens": x["tokens"],
                    }
                )
    emit("commands.csv", rows)


def main():
    groups = read_all()
    overview = summarize(groups)
    compare(groups)
    comparison(groups)
    startup()
    audit()
    clients()
    commands()
    if (ROOT / "reader.template").is_file():
        from viewer import generate

        generate(groups)
    print(
        f"Checked {sum(s['n'] for s in overview)} isolated or legacy requests in {len(overview)} groups."
    )


if __name__ == "__main__":
    main()
