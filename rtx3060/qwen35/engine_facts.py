"""Extract numeric facts only from private vLLM logs for the run archive."""

import csv
import re
import sys
from pathlib import Path

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    [
        "tag",
        "model_gib",
        "load_s",
        "kv_available_gib",
        "capture_s",
        "initialization_s",
        "compile_s",
        "marlin_ops",
        "custom_proposer",
    ]
)
for name in sys.argv[1:]:
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Invalid run name")
    log = Path(name + ".log")
    if not log.exists():
        continue
    s = log.read_text(errors="replace")
    model = re.search(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", s)
    kv = re.search(r"Available KV cache memory: ([\d.]+) GiB", s)
    graph = re.search(r"Graph capturing finished in ([\d.]+) secs", s)
    engine = re.search(
        r"init engine .*? took ([\d.]+) s(?: \(compilation: ([\d.]+) s\))?", s
    )
    ops = re.findall(r"linear\s+\|\s+(\d+)\s+\|\s+MarlinLinearKernel", s)
    method = re.search(r"Using custom speculative method '([a-z_]+)'", s)
    if model:
        writer.writerow(
            [
                name,
                *model.groups(),
                kv[1] if kv else "",
                graph[1] if graph else "",
                *(engine.groups() if engine else ("", "")),
                "+".join(ops),
                method[1] if method else "",
            ]
        )
