"""Record vLLM's resident library *file offsets* for a later prefetch.

Run once against our own warm benchmark. Reads only the presence bit in
Linux pagemap for file-backed libraries. No mapped bytes or process
addresses are saved. Omitting this file simply disables these hints.
"""

import json
import os
import sys
from pathlib import Path

from track import read_config


def library_pages(base, pids):
    size = os.sysconf("SC_PAGE_SIZE")
    pages = {}
    for pid in pids:
        proc = Path("/proc") / str(pid)
        assert proc.stat().st_uid == os.getuid()
        with (proc / "pagemap").open("rb") as info:
            for line in (proc / "maps").read_text().splitlines():
                fields = line.split()
                if len(fields) != 6 or not fields[1].endswith("p"):
                    continue
                file = Path(fields[5])
                if (
                    not file.is_relative_to(base)
                    or ".so" not in file.name
                    or file.is_symlink()
                ):
                    continue
                a, b = [int(v, 16) // size for v in fields[0].split("-")]
                start = int(fields[2], 16) // size
                info.seek(8 * a)
                flags = info.read(8 * (b - a))[7::8]
                indices = pages.setdefault(str(file.relative_to(base)), set())
                indices.update(start + i for i, v in enumerate(flags) if v >= 128)
    records = []
    for file, indices in pages.items():
        if not indices:
            continue
        ranges = []
        for idx in sorted(indices):
            if ranges and idx <= ranges[-1][1] + 4:
                ranges[-1][1] = idx + 1
            else:
                ranges.append([idx, idx + 1])
        stat = (base / file).stat()
        records.append(
            {
                "name": file,
                "size": stat.st_size,
                "ranges": [[a * size, (b - a) * size] for a, b in ranges],
            }
        )
    return sorted(records, key=lambda r: -sum(pair[1] for pair in r["ranges"]))


if __name__ == "__main__":
    if sys.argv[1].endswith(".json"):
        plan = json.loads(Path(sys.argv[1]).read_text())
        for item in plan:
            ranges = []
            for offset, size in item["ranges"]:
                if ranges and offset <= sum(ranges[-1]) + 65536:
                    ranges[-1][1] = offset + size - ranges[-1][0]
                else:
                    ranges.append([offset, size])
            item["ranges"] = ranges
    else:
        _, api, engine, _ = read_config(sys.argv[1])
        base = Path(".venv/lib/python3.12/site-packages").resolve(strict=True)
        plan = library_pages(base, [api, engine])
    f = Path(sys.argv[2])
    with f.open("x") as output:
        print(json.dumps(plan, separators=(",", ":")), file=output)
    print(
        len(plan),
        "files",
        sum(len(r["ranges"]) for r in plan),
        "ranges",
        round(sum(x[1] for r in plan for x in r["ranges"]) / 2**20, 2),
        "MiB",
    )
