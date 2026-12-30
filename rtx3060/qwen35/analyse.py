"""Verify single-request traces and generate the comparison tables offline."""

import csv
import json
from itertools import pairwise
from math import isclose
from pathlib import Path
from statistics import median

from messages import cases

BASE = Path(__file__).resolve().parent
ROOT = BASE / "results"
EXPECTED = list(cases())
LENGTHS = (64, 128, 256, 512, 1024, 2048, 3072, 4000)


def check(rows):
    for a, b in pairwise(rows):
        assert a["end"] <= b["start"]
        if "after" in a:
            assert a["after"] == b["before"]
    for row in rows:
        assert row["temperature"] == 0.7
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
        data["peak_device_mib"] = max(int(r[3]) for r in gpu)
        data["peak_temp_c"] = max(float(r[5]) for r in gpu)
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


def main():
    summaries = []
    groups = []
    lengths = []
    timings = []
    count = 0
    for path in sorted(ROOT.glob("q*.jsonl")):
        name = path.stem
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert rows
        check(rows)
        count += len(rows)
        if rows[0]["case"].isdigit():
            assert len(rows) % len(LENGTHS) == 0
            for i, r in enumerate(rows):
                assert (
                    r["limit"] == 8 and int(r["case"]) == r["input_tokens"] in LENGTHS
                )
                assert r["trial"] == 1 + i // 8 and r["seed"] == 358 + r["trial"]
            for size in LENGTHS:
                sub = [r for r in rows if r["input_tokens"] == size]
                assert sorted(r["trial"] for r in sub) == list(
                    range(1, len(rows) // 8 + 1)
                )
                lengths.append(summarize(name, "synthetic", sub))
            continue
        assert len(rows) == len(EXPECTED) == 24
        for i, (r, (case, turns)) in enumerate(zip(rows, EXPECTED)):
            assert r["case"] == case and r.get("messages", turns) == turns
            assert r["limit"] == 1536 and r["seed"] == 359 + i
            if "after" not in r:
                assert name == "q3original"
            timings.append(
                {
                    "run": name,
                    **{
                        k: r.get(k, "")
                        for k in (
                            "case",
                            "input_tokens",
                            "generated",
                            "words",
                            "finish",
                            "prefill_ms",
                            "visible_ms",
                            "e2e_ms",
                            "decode_tps",
                        )
                    },
                }
            )
        summaries.append(summarize(name, "messages", rows))
        for group in ("texts", "email", "chat", "long"):
            groups.append(
                summarize(
                    name, group, [r for r in rows if r["case"].startswith(group + "-")]
                )
            )
    write("summary.csv", summaries)
    write("groups.csv", groups)
    write("lengths.csv", lengths)
    write("timings.csv", timings)
    print(
        f"Verified {count} timed requests across {len(summaries)} message runs and {len(lengths) // len(LENGTHS)} length sweeps."
    )


if __name__ == "__main__":
    main()
