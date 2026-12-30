"""Recheck loopback timings in the prose traces. Regenerate both CSV tables."""

import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median

from messages import cases

here = Path(__file__).resolve().parent
root = here / "results"
expected = dict(cases())
groups = list(dict.fromkeys(k.split("-")[0] for k in expected))


def read(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == len(expected) == 24
    assert {r["case"] for r in rows} == set(expected)
    assert len({r["temperature"] for r in rows}) == 1
    assert all(a["end"] <= b["start"] for a, b in itertools.pairwise(rows))
    for row in rows:
        assert row["messages"] == expected[row["case"]]
        assert row["cached"] in [None, 0]
        assert row["finish"] in ("stop", "length")
        assert row["reply"].strip() and row["words"] == len(row["reply"].split())
        assert row["words"] > 0 and row["input_tokens"] > 0
        assert 0 < row["generated"] <= row["limit"]
        assert math.isclose(
            1000 * (row["end"] - row["start"]), row["e2e_ms"], abs_tol=0.00006
        )
        assert 0 < row["visible_ms"] <= row["e2e_ms"]
        chunks = row["chunks"]
        assert row["first_token_ms"] == chunks[0][0]
        assert row["generated"] == chunks[-1][1] and chunks[-1][0] <= row["e2e_ms"]
        assert all(a[0] < b[0] and a[1] < b[1] for a, b in itertools.pairwise(chunks))
        if len(chunks) > 1:
            assert math.isclose(
                (chunks[-1][1] - chunks[0][1]) * 1000 / (chunks[-1][0] - chunks[0][0]),
                row["decode_tps"],
                abs_tol=0.0001,
            )
        else:
            assert row["decode_tps"] is None
    return {r["case"]: r for r in rows}


def summarise(tag, section, rows):
    times = [r["e2e_ms"] for r in rows]
    total = sum(times) / 1000
    tokens = sum(r["generated"] for r in rows)
    words = sum(r["words"] for r in rows)
    decode = [r["decode_tps"] for r in rows if r["decode_tps"] is not None]
    return {
        "run": tag,
        "temp": rows[0]["temperature"],
        "limit": rows[0]["limit"],
        "set": section,
        "n": len(rows),
        "stopped": sum(r["finish"] == "stop" for r in rows),
        "median_first_visible_ms": round(median(r["visible_ms"] for r in rows), 2),
        "median_first_token_ms": round(median(r["first_token_ms"] for r in rows), 2),
        "median_total_ms": round(median(times), 2),
        "median_words": median(r["words"] for r in rows),
        "median_tokens": median(r["generated"] for r in rows),
        "median_decode_tps": round(median(decode), 2) if decode else "",
        "overall_tps": round(tokens / total, 2),
        "overall_words_s": round(words / total, 2),
        "total_seconds": round(total, 4),
        "tokens": tokens,
        "words": words,
        "p90_total_ms": round(sorted(times)[math.ceil(0.9 * len(rows)) - 1], 2),
        "p90_visible_ms": round(
            sorted(r["visible_ms"] for r in rows)[math.ceil(0.9 * len(rows)) - 1], 2
        ),
        "decode_observations": len(decode),
    }


def save(name, rows):
    if not rows:
        return
    with (here / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    runs = {p.stem: read(p) for p in sorted(root.glob("*.jsonl"))}
    assert runs
    summary = []
    pairs = []
    by_case = []
    system = []
    for tag, by_id in runs.items():
        rows = list(by_id.values())
        for row in rows:
            by_case.append(
                {
                    "run": tag,
                    **{
                        field: row[field]
                        for field in [
                            "case",
                            "temperature",
                            "seed",
                            "limit",
                            "input_tokens",
                            "generated",
                            "finish",
                            "words",
                            "first_token_ms",
                            "visible_ms",
                            "e2e_ms",
                            "decode_tps",
                        ]
                    },
                }
            )
        gpu = list(csv.reader((root / (tag + "-gpu.csv")).read_text().splitlines()))[1:]
        host = list(csv.reader((root / (tag + "-host.csv")).read_text().splitlines()))[
            1:
        ]
        active = [
            r
            for r in host
            if float(r[0]) < rows[-1]["end"] and float(r[1]) > rows[0]["start"]
        ]
        assert active and gpu
        system.append(
            {
                "run": tag,
                "gpu_peak_mib": max(int(r[3]) for r in gpu),
                "gpu_peak_c": max(float(r[5]) for r in gpu),
                "gpu_median_sm_mhz": median(int(r[6]) for r in gpu if int(r[2]) > 50),
                "host_median_cpu_idle_pct": round(
                    median(float(r[2]) for r in active), 2
                ),
                "host_median_iowait_pct": round(median(float(r[3]) for r in active), 2),
                "host_min_avail_mib": min(int(r[6]) for r in active),
            }
        )

        for section in ["all", *groups]:
            chosen = [
                r
                for r in rows
                if section == "all" or r["case"].startswith(section + "-")
            ]
            summary.append(summarise(tag, section, chosen))
        for ref, prior in runs.items():
            if ref == tag or next(iter(prior.values()))["limit"] != rows[0]["limit"]:
                continue
            if not all(
                r["temperature"] == prior[k]["temperature"]
                and r["seed"] == prior[k]["seed"]
                for k, r in by_id.items()
            ):
                continue
            for section in ["all", *groups]:
                ids = [
                    k
                    for k in expected
                    if section == "all" or k.startswith(section + "-")
                ]
                same = [k for k in ids if by_id[k]["reply"] == prior[k]["reply"]]
                first = sum(prior[k]["e2e_ms"] for k in ids)
                last = sum(by_id[k]["e2e_ms"] for k in ids)
                left = sum(prior[k]["e2e_ms"] for k in same)
                right = sum(by_id[k]["e2e_ms"] for k in same)
                pairs.append(
                    {
                        "reference": ref,
                        "run": tag,
                        "set": section,
                        "n": len(ids),
                        "equal_text": len(same),
                        "faster": sum(
                            by_id[k]["e2e_ms"] < prior[k]["e2e_ms"] for k in ids
                        ),
                        "ref_seconds": round(first / 1000, 4),
                        "run_seconds": round(last / 1000, 4),
                        "speedup": round(first / last, 4),
                        "pct_saved": round(100 * (1 - last / first), 2),
                        "equal_ref_s": round(left / 1000, 4),
                        "equal_run_s": round(right / 1000, 4),
                        "equal_speedup": round(left / right, 4) if right else "",
                    }
                )
    save("timings.csv", by_case)
    save("load.csv", system)
    save("summary.csv", summary)
    save("comparisons.csv", pairs)
    print(
        "Verified",
        len(runs) * len(expected),
        "timed replies across",
        len(runs),
        "runs.",
    )


if __name__ == "__main__":
    main()
