"""Sanity-check the client traces, recompute rates, and regenerate CSV summaries."""

import csv
import itertools
import json
import math
from pathlib import Path
from statistics import median

from report import rows

root = Path(__file__).resolve().parent
d = root / "results"
files = sorted(d.glob("*.jsonl"))
assert files
n = 0
with (root / "summary.csv").open("w") as out, (root / "coding.csv").open("w") as coding:
    w = csv.writer(out, lineterminator="\n")
    c = csv.writer(coding, lineterminator="\n")
    w.writerow(
        [
            "run",
            "kind",
            "input",
            "output",
            "concurrency",
            "batches",
            "ttft_ms",
            "end_to_end_ms",
            "per_stream_decode_tps",
            "total_output_tps",
            "min_total_tps",
            "max_total_tps",
        ]
    )
    c.writerow(
        [
            "run",
            "requests",
            "ast_matches",
            "median_ttft_ms",
            "median_decode_tps",
            "median_request_ms",
            "seconds",
            "output_tokens",
        ]
    )
    for path in files:
        data = list(map(json.loads, path.read_text().splitlines()))
        keep = []
        for batch in data:
            responses = batch["requests"]
            assert batch["width"] == len(responses)
            elapsed = max(r["end"] for r in responses) - min(
                r["start"] for r in responses
            )
            assert abs(elapsed * 1000 - batch["wall_ms"]) <= 0.001
            assert (
                abs(
                    sum(r["generated"] for r in responses) / elapsed
                    - batch["output_tps"]
                )
                < 0.001
            )
            for r in responses:
                n += 1
                assert r["prompt"] == batch["prompt"] and r["generated"] == batch["gen"]
                chunks = r["chunks"]
                assert chunks[0] == [r["ttft_ms"], r["first_n"]]
                assert chunks[-1][1] == r["generated"] and chunks[-1][0] <= r["e2e_ms"]
                assert all(
                    a[0] <= b[0] and a[1] < b[1] for a, b in itertools.pairwise(chunks)
                )
                speed = (
                    (chunks[-1][1] - chunks[0][1])
                    * 1000.0
                    / (chunks[-1][0] - chunks[0][0])
                )
                assert math.isclose(speed, r["decode_tps"], rel_tol=0.0005)
            assert (
                abs(median(r["decode_tps"] for r in responses) - batch["decode_tps"])
                < 0.001
            )
            if not batch["warmup"]:
                keep.append(batch)
        if "task" in keep[0]:
            assert len(keep) == 6
            score = ""
            scores = path.with_suffix(".jsonl.scores")
            if scores.exists():
                s = list(map(json.loads, scores.read_text().splitlines()))
                assert len(s) == len(keep)
                assert all(x["generated"] == y["gen"] for x, y in zip(s, keep))
                score = sum(x["ast_match"] for x in s)
            c.writerow(
                [
                    path.stem,
                    len(keep),
                    score,
                    round(median(r["ttft_ms"] for r in keep), 2),
                    round(median(r["decode_tps"] for r in keep), 2),
                    round(median(r["e2e_ms"] for r in keep), 2),
                    round(sum(r["e2e_ms"] for r in keep) / 1000, 3),
                    sum(r["gen"] for r in keep),
                ]
            )
        else:
            w.writerows(rows(path))
print("Validated", n, "requests including warm-ups across", len(files), "traces.")
