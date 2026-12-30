"""Join host and GPU telemetry with the request clock for the final sweeps."""

import csv
import json
from pathlib import Path
from statistics import median

p = Path(__file__).resolve().parent
data = p / "results"
with (p / "load.csv").open("w") as file:
    out = csv.writer(file, lineterminator="\n")
    out.writerow(
        [
            "run",
            "group",
            "median_cpu_idle_pct",
            "median_cpu_wait_pct",
            "median_io_pressure_pct",
            "min_avail_mib",
            "gpu_peak_mib_run",
            "gpu_peak_c_run",
            "samples",
        ]
    )
    for f in sorted(data.glob("*-host.csv")):
        tag = f.stem[:-5]
        host = [
            list(map(float, row))
            for row in list(csv.reader(f.read_text().splitlines()))[1:]
        ]
        gpu = list(csv.reader((data / (tag + "-gpu.csv")).read_text().splitlines()))[1:]
        for case in [
            "edits",
            "fresh",
            "new_code",
            "writing",
            "holdout",
            "mixed",
            "transfer",
        ]:
            path = data / (tag + "-" + case + ".jsonl")
            if not path.exists():
                continue
            reqs = [
                json.loads(row)["requests"][0] for row in path.read_text().splitlines()
            ]
            selected = [
                r for r in host if r[0] < reqs[-1]["end"] and r[1] > reqs[0]["start"]
            ]
            if not selected:
                continue
            out.writerow(
                [
                    tag,
                    case,
                    *[round(median(row[i] for row in selected), 2) for i in (2, 4, 5)],
                    min(int(row[6]) for row in selected),
                    max(int(row[3]) for row in gpu),
                    max(float(row[5]) for row in gpu),
                    len(selected),
                ]
            )
