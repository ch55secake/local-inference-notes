"""Validate idle probes and summarize observed latency and Linux counters."""

import argparse
import csv
import json
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIB = 1024**2


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check(r):
    assert type(r["enabled"]) is bool and type(r["wide"]) is bool
    assert r["probe"] in ("chat", "edit")
    assert r["target_idle_s"] <= r["idle_s"]
    assert r["limit_mib"] <= 96 and r["min_available_mib"] >= 1536
    assert 0 <= r["kept_bytes"] <= r["limit_mib"] * MIB
    assert r["resident_bytes"] > 0 and r["prepare_ms"] >= 0
    if r["enabled"]:
        assert r["kept_bytes"] + r["skipped_bytes"] == r["resident_bytes"]
        assert r["views"] and r["kept_bytes"]
    else:
        assert r["views"] == r["kept_bytes"] == r["skipped_bytes"] == 0
    assert len(r["calibration"]) == (3 if r["wide"] else 1)
    assert all(0 < v < t for v, t in r["calibration"])
    if "calibration_proc" in r:
        assert len(r["calibration_proc"]) == len(r["calibration"])
    assert 0 < r["first_token_ms"] <= r["visible_ms"] <= r["e2e_ms"]
    assert r["chunks"][0][0] == r["first_token_ms"]
    assert r["chunks"][-1][1] == r["generated"] <= r["limit"] == 64
    assert all(a <= b and i < j for (a, i), (b, j) in pairwise(r["chunks"]))
    assert r["reply"].strip() and r["visible_chunks_ms"][0] == r["visible_ms"]
    assert not r["cached"]
    assert r["seed"] == 35821 and r["temperature"] == (
        0.7 if r["probe"] == "chat" else 0
    )
    d = r["counts"]
    assert d["request_prefill_time_seconds_count"] == 1
    assert d["draft_tokens"] == (4 if r["probe"] == "chat" else 6) * d["drafts"]
    assert d["accepted_tokens"] <= d["verified_tokens"] == d["draft_tokens"]


def metrics(r):
    p = r["proc"]
    assert min(p["api_majflt"], p["engine_majflt"], p["io_stall_us"]) >= 0
    return {
        "prompt_tokens": r["input_tokens"],
        "token_ms": r["first_token_ms"],
        "text_ms": r["visible_ms"],
        "wall_ms": r["e2e_ms"],
        "api_major": p["api_majflt"],
        "engine_major": p["engine_majflt"],
        "read_mib": (p["api_read_bytes"] + p["engine_read_bytes"]) / MIB,
        "io_stall_ms": p["io_stall_us"] / 1000,
        "memory_stall_ms": p["memory_stall_us"] / 1000,
        "swap_delta_mib": p["swap_bytes"] / MIB,
    }


def probes():
    for path in sorted((HERE / "data").glob("*.jsonl")):
        records = rows(path)
        assert records and all(i["epoch"] < j["epoch"] for i, j in pairwise(records))
        for index, r in enumerate(records):
            assert index == r["slot"]
            check(r)
            before, after = r["baseline"], r["pre"]
            yield {
                "run": path.stem,
                "slot": index,
                "prompt": r["probe"],
                "hold": r["enabled"],
                "idle_s": r["idle_s"],
                "observed_mib": r["resident_bytes"] / MIB,
                "kept_mib": r["kept_bytes"] / MIB,
                "prepare_ms": r["prepare_ms"],
                "min_available_mib": r["min_available_mib"],
                "idle_some_memory_s": (after["memory_us"] - before["memory_us"]) / 1e6,
                "idle_some_io_s": (after["io_us"] - before["io_us"]) / 1e6,
                "warm_text_ms": r["calibration"][-1][0],
                **metrics(r),
            }


def controls():
    for name in ("installed", "installed-reverse"):
        records = rows(HERE.parent / "vocabulary/data" / name / "result.jsonl")
        prime = [r for r in records if r["group"] == "prime"]
        first = next(r for r in records if r["group"] == "new-edits")
        assert len(prime) == (3 if name == "installed" else 5)
        for n, row in enumerate(prime + [first]):
            yield {
                "run": name,
                "index": n,
                "case": row["case"],
                "k": row["k"],
                **metrics(row),
            }


def generate(out):
    for path, items in (("idle", probes()), ("controls", controls())):
        data = list(items)
        with (out / (path + ".csv")).open("w", newline="") as fp:
            writer = csv.DictWriter(fp, list(data[0]), lineterminator="\n")
            writer.writeheader()
            for r in data:
                writer.writerow(
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in r.items()
                    }
                )
        print(f"{path}: {len(data)} requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    generate(parser.parse_args().out)
