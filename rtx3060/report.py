"""Print medians of runs (not the fastest request), ignoring warm-ups."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def rows(path):
    data = defaultdict(list)
    for line in path.read_text().splitlines():
        trial = json.loads(line)
        if trial["warmup"]:
            continue
        group = (trial["kind"], trial["prompt"], trial["gen"], trial["width"])
        data[group].append(trial)
    for (kind, prompt, gen, width), trials in data.items():

        def measure(metric, trials=trials):
            return median(i[metric] for i in trials)

        yield [
            path.stem,
            kind,
            prompt,
            gen,
            width,
            len(trials),
            round(measure("ttft_ms"), 2),
            round(measure("e2e_ms"), 2),
            round(measure("decode_tps"), 2),
            round(measure("output_tps"), 2),
            round(min(i["output_tps"] for i in trials), 2),
            round(max(i["output_tps"] for i in trials), 2),
        ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout, lineterminator="\n")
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
    for p in map(Path, sys.argv[1:]):
        w.writerows(rows(p))
