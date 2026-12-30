"""Verify single-request traces and generate the comparison tables offline."""

import csv
import json
from datetime import datetime
from itertools import pairwise
from math import isclose
from pathlib import Path
from statistics import median

from holdout import CASES
from messages import cases
from outside import EXAMPLES

BASE = Path(__file__).resolve().parent
ROOT = BASE / "results"
EXPECTED = list(cases())
LENGTHS = (64, 128, 256, 512, 1024, 2048, 3072, 4000)


def check(rows, temperature=0.7):
    for a, b in pairwise(rows):
        assert a["end"] <= b["start"]
        if "after" in a:
            assert a["after"] == b["before"]
    for row in rows:
        assert row["temperature"] == temperature
        assert row["cached"] in (None, 0)
        assert row["finish"] in ("stop", "length")
        assert 0 < row["generated"] <= row["limit"]
        assert row["words"] == len(row["reply"].split()) > 0
        assert "<think>" not in row["reply"] and "</think>" not in row["reply"]
        assert isclose(
            row["e2e_ms"], 1000 * (row["end"] - row["start"]), abs_tol=0.00006
        )
        assert 0 < row["first_token_ms"] <= row["visible_ms"] <= row["e2e_ms"]
        if "chunks" in row:
            c = row["chunks"]
            assert c[0][0] == row["first_token_ms"] and c[-1][1] == row["generated"]
            assert all(x[0] < y[0] and x[1] < y[1] for x, y in pairwise(c))
            if len(c) > 1:
                assert isclose(
                    row["decode_tps"],
                    (c[-1][1] - c[0][1]) * 1000 / (c[-1][0] - c[0][0]),
                )
            else:
                assert row["decode_tps"] is None
        if "after" in row:
            d = {k: v - row["before"][k] for k, v in row["after"].items()}
            assert d["request_prefill_time_seconds_count"] == 1
            assert d["request_prompt_tokens_sum"] == row["input_tokens"]
            assert d["request_prefill_kv_computed_tokens_sum"] == row["input_tokens"]
            for metric, col in (
                ("request_prefill_time", "prefill_ms"),
                ("request_queue_time", "queue_ms"),
                ("time_to_first_token", "engine_ttft_ms"),
            ):
                assert isclose(1000 * d[metric + "_seconds_sum"], row[col])


def summarize(name, group, rows):
    def mid(k):
        values = [r[k] for r in rows if r.get(k) is not None]
        return round(median(values), 3) if values else ""

    def total(k):
        return sum(r[k] for r in rows)

    seconds = total("e2e_ms") / 1000
    data = {
        "run": name,
        "workload": group,
        "n": len(rows),
        "stopped": sum(r["finish"] == "stop" for r in rows),
        "median_prompt_tokens": mid("input_tokens"),
        "median_prefill_ms": mid("prefill_ms"),
        "median_queue_ms": mid("queue_ms"),
        "median_visible_ms": mid("visible_ms"),
        "median_elapsed_ms": mid("e2e_ms"),
        "median_words": mid("words"),
        "total_words": total("words"),
        "output_tokens": total("generated"),
        "request_seconds": round(seconds, 4),
        "words_per_s": round(total("words") / seconds, 2),
        "output_tps_including_wait": round(total("generated") / seconds, 2),
        "median_decode_tps": mid("decode_tps"),
        "prefill_tps": round(1000 * total("input_tokens") / total("prefill_ms"), 2)
        if "prefill_ms" in rows[0]
        else "",
    }
    if group == "messages" and (ROOT / (name + "-gpu.csv")).exists():
        with (ROOT / (name + "-gpu.csv")).open() as f:
            gpu = list(csv.reader(f))[1:]
        assert gpu
        data["chat_peak_temp_c"] = max(float(r[5]) for r in gpu)
        with (ROOT / (name + "-host.csv")).open() as f:
            host = list(csv.DictReader(f))
        data["median_io_pressure_pct"] = round(
            median(float(r["io_pressure_pct"]) for r in host), 2
        )
    return data


def write(file, rows):
    if not rows:
        return
    with (BASE / file).open("w") as out:
        w = csv.DictWriter(
            out,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def read(tag, suffix):
    return list(map(json.loads, (ROOT / (tag + suffix)).read_text().splitlines()))


def csvrows(tag, suffix):
    with (ROOT / (tag + suffix)).open() as file:
        return list(csv.reader(file))[1:]


def memory(tag):
    lifetime = csvrows(tag, "-lifetime.csv")
    chat = csvrows(tag, "-gpu.csv")
    assert all(len(r) == 9 for r in lifetime)
    assert all(a[0] <= b[0] for a, b in pairwise(lifetime))
    assert lifetime[0][0] < chat[0][0] < chat[-1][0] < lifetime[-1][0]
    initial = [r for r in lifetime if r[0] < chat[0][0]]
    during = [r for r in lifetime if chat[0][0] <= r[0] <= chat[-1][0]]
    engine = csvrows(tag, "-engine.csv")
    assert len(engine) == 1 and engine[0][0] == tag
    start = float((ROOT / (tag + ".started")).read_text())
    # The Rake host logged timestamps in UTC.
    ready = datetime.strptime(
        chat[0][0] + "+0000", "%Y/%m/%d %H:%M:%S.%f%z"
    ).timestamp()
    assert 0 < ready - start < 3600
    return {
        "model_gib": float(engine[0][1]),
        "launch_to_chat_sampler_s": round(ready - start, 2),
        "startup_peak_mib": max(int(r[1]) for r in initial),
        "chat_peak_mib": max(
            max(int(r[1]) for r in during), max(int(r[3]) for r in chat)
        ),
        "chat_free_mib": min(int(r[2]) for r in during),
        "chat_thermal_limit_pct": round(
            100 * sum(r[8].strip() == "Active" for r in during) / len(during), 2
        ),
        "whole_run_peak_mib": max(int(r[1]) for r in lifetime),
        "min_free_mib": min(int(r[2]) for r in lifetime),
        "peak_temp_c": max(float(r[3]) for r in lifetime),
        "thermal_limit_samples": sum(r[8].strip() == "Active" for r in lifetime),
    }


def speed(rows):
    # Weight by the actual number of tokens streamed after the first event.
    tokens = sum(r["generated"] - r["chunks"][0][1] for r in rows)
    elapsed = sum(r["chunks"][-1][0] - r["chunks"][0][0] for r in rows)
    steps = sum(len(r["chunks"]) - 1 for r in rows)
    return {
        "pooled_decode_tps": round(tokens * 1000 / elapsed, 3),
        "tokens_per_stream_step": round(tokens / steps, 3),
        "ms_per_stream_step": round(elapsed / steps, 3),
    }


def matches(rows, other):
    assert len(rows) == len(other)
    equal = []
    rates = []
    for a, b in zip(rows, other, strict=True):
        for k in ("case", "temperature", "seed", "input_tokens", "limit"):
            assert a[k] == b[k], k
        if a["reply"] == b["reply"]:
            equal.append((a, b))
        rates.append(b["decode_tps"] / a["decode_tps"])
    return {
        "same_replies": len(equal),
        "same_reference_s": round(sum(a["e2e_ms"] for a, _ in equal) / 1000, 4),
        "same_run_s": round(sum(b["e2e_ms"] for _, b in equal) / 1000, 4),
        "faster_replies": sum(
            b["e2e_ms"] < a["e2e_ms"] for a, b in zip(rows, other, strict=True)
        ),
        "faster_streams": sum(rate > 1 for rate in rates),
        "median_of_paired_stream_ratios": round(median(rates), 4),
    }


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    summary, details, lengths, validation, fresh = [], [], [], [], []
    reference = read("qzref", ".jsonl")
    ref_greedy = read("qzref", ".greedy")
    tags = sorted(
        ROOT.glob("qz*.cli"), key=lambda p: float(p.with_suffix(".started").read_text())
    )
    last = 0
    for file in tags:
        tag = file.stem
        args = file.read_text().strip().split()
        if args == ["bash", "chat9.sh", tag]:
            args = [
                "RAKE_DRAFT_BITS=4",
                "RAKE_GPU_FRACTION=0.90",
                "bash",
                "fast9.sh",
                "9b",
                "p4s96",
                tag,
            ]
        assert args[-1] == tag and args[-3] == "9b"
        mode = args[-2]
        env = dict(arg.split("=", 1) for arg in args if "=" in arg)
        log = (ROOT / f"{tag}-load.txt").read_text()
        if mode != "plain":
            assert "Shared MTP verified both target layers" in log
        if mode.startswith(("p", "g")) and "s" in mode and not mode.endswith("s0"):
            width = int(mode.split("s")[-1]) * 1024
            assert f"Rake draft projects [0,{width})" in log
        if "RAKE_DRAFT_BITS" in env:
            assert (
                f"Rake draft Marlin W{env['RAKE_DRAFT_BITS']} group 32 verified" in log
            )
        if "RAKE_RESCORE" in env:
            assert f"Rescore {env['RAKE_RESCORE']}." in log
        if "RAKE_HEAD_BITS" in env:
            assert f"Rake target W{env['RAKE_HEAD_BITS']} enabled." in log
        if "RAKE_VERIFY" in env:
            assert f"{env['RAKE_VERIFY']} verification" in log
        rows = read(tag, ".jsonl")
        check(rows)
        assert [r["case"] for r in rows] == [case for case, _ in EXPECTED]
        assert [r["seed"] for r in rows] == list(range(359, 359 + len(rows)))
        assert rows[0]["start"] > last
        groups = [rows]
        summary.append(
            {
                **summarize(tag, "messages", rows),
                "mode": mode,
                "main_head_bits": env.get("RAKE_HEAD_BITS", 16),
                "draft_head_bits": env.get("RAKE_DRAFT_BITS", 16)
                if mode != "plain"
                else "",
                "rescored_candidates": env.get("RAKE_RESCORE", 0),
                "verifier": env.get("RAKE_VERIFY", "standard")
                if mode != "plain"
                else "",
                "gpu_fraction": env.get("RAKE_GPU_FRACTION", 0.87),
                **speed(rows),
                **memory(tag),
                **matches(reference, rows),
            }
        )
        for start in range(0, len(rows), 6):
            group = rows[start : start + 6]
            details.append(
                {
                    **summarize(tag, group[0]["case"].split("-")[0], group),
                    **speed(group),
                }
            )
        greedy = read(tag, ".greedy")
        check(greedy, 0)
        assert rows[-1]["end"] <= greedy[0]["start"] and len(greedy) == 6
        assert all(r["finish"] == "stop" for r in greedy)
        outside = read(tag, ".outside")
        check(outside, 0)
        assert greedy[-1]["end"] <= outside[0]["start"]
        assert [r["expected"] for r in outside] == EXAMPLES
        groups.extend([greedy, outside])
        split = (
            int(mode.split("s")[-1]) * 1024 if mode[0] in "pg" and "s" in mode else 0
        )
        validation.append(
            {
                **summarize(tag, "greedy", greedy),
                **matches(ref_greedy, greedy),
                **speed(greedy),
                "copy_passes": sum(r["reply"] == r["expected"] for r in outside),
                "outside_with_excluded_id": sum(
                    any(split <= i < 248032 for i in r["ids"]) for r in outside
                )
                if split
                else "",
            }
        )
        if (ROOT / (tag + ".holdout")).exists():
            extra = read(tag, ".holdout")
            check(extra)
            assert len(extra) == len(CASES)
            assert [r["case"] for r in extra] == [
                f"new-{i + 1}" for i in range(len(CASES))
            ]
            assert [r["seed"] for r in extra] == list(range(970, 970 + len(extra)))
            groups.append(extra)
            # The repeat reference overlapped high memory and I/O pressure.
            # Preserve the absolute observations without estimating a gain.
            fresh.append(
                {
                    **summarize(tag, "new", extra),
                    **speed(extra),
                    "note": "High host pressure" if tag in ("qzret", "qzbest") else "",
                }
            )
        if (ROOT / (tag + "lengths.jsonl")).exists():
            sweep = read(tag, "lengths.jsonl")
            check(sweep)
            assert len(sweep) == len(LENGTHS) * 3
            groups.append(sweep)
            for n in LENGTHS:
                group = [r for r in sweep if int(r["case"]) == n]
                assert [r["trial"] for r in group] == [1, 2, 3]
                assert all(r["input_tokens"] == n for r in group)
                lengths.append(summarize(tag, n, group))
            summary[-1]["sweep_peak_mib"] = max(
                int(r[3]) for r in csvrows(tag, "lengths-gpu.csv")
            )
        for batch in sorted(groups, key=lambda g: g[0]["start"]):
            assert last <= batch[0]["start"]
            last = batch[-1]["end"]
        print(
            tag,
            mode,
            summary[-1]["median_decode_tps"],
            summary[-1]["chat_peak_mib"],
            validation[-1]["same_replies"],
            validation[-1]["copy_passes"],
        )
    for name, data in (
        ("summary", summary),
        ("categories", details),
        ("lengths", lengths),
        ("validation", validation),
        ("holdout", fresh),
    ):
        write(name + ".csv", data)


if __name__ == "__main__":
    main()
