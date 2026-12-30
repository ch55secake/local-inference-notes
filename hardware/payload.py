"""Count checkpoint bytes by component using metadata only. Never read a tensor."""

import argparse
import csv
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import catalogue

HERE = Path(__file__).resolve().parent
LIMIT = 32 * 2**20
PARTS = ("text", "ple", "vision", "mtp", "other")


def metadata_range(url, size, start, end):
    """Require the exact partial response before reading any response body."""
    if start not in (0, 8) or not start <= end < size or end >= LIMIT + 8:
        raise ValueError("Unexpected metadata range")
    if (start == 0 and end != 7) or (start == 8 and end <= 8):
        raise ValueError("Expected length or JSON range")
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as reply:
        length = end - start + 1
        if (
            reply.status != 206
            or reply.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
            or reply.headers.get("Content-Encoding", "identity") != "identity"
            or int(reply.headers.get("Content-Length", length)) != length
        ):
            raise ValueError("Server did not confirm the exact metadata range")
        raw = reply.read(length)
        if len(raw) != length:
            raise ValueError("Truncated metadata response")
        return raw


def classify(raw, data_size, expected):
    entries = json.loads(raw)
    entries.pop("__metadata__", None)
    if Counter(catalogue.part(key) for key in entries) != expected:
        raise ValueError("Index and header disagree about tensor counts")
    spans = sorted(
        (*v["data_offsets"], catalogue.part(key)) for key, v in entries.items()
    )
    totals = Counter()
    at = 0
    for start, stop, group in spans:
        if start != at or not start <= stop <= data_size:
            raise ValueError("Discontinuous or overlapping payload")
        totals[group] += stop - start
        at = stop
    if at != data_size:
        raise ValueError("Header leaves unaccounted data")
    return dict(sorted(totals.items()))


def inspect(base, name, record):
    if not re.fullmatch(r"[\w.-]+\.safetensors", name):
        raise ValueError("Unexpected shard name")
    url, size = base + name, record["bytes"]
    n = int.from_bytes(metadata_range(url, size, 0, 7), "little")
    if not 2 < n <= LIMIT or n + 8 >= size:
        raise ValueError("Invalid header size")
    parts = record["parts"]
    report = {"header": n + 8}
    if len(parts) == 1:
        report["parts"] = {next(iter(parts)): size - n - 8}
    else:
        raw = metadata_range(url, size, 8, 7 + n)
        report["parts"] = classify(raw, size - n - 8, parts)
        report["header_sha256"] = hashlib.sha256(raw).hexdigest()
    return name, report


def measure(entry, workers=2):
    repo, rev = entry["repo"], entry["revision"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(
        "[a-f0-9]{40}", rev
    ):
        raise ValueError("Invalid revision")
    url = f"https://huggingface.co/{repo}/resolve/{rev}/"
    with ThreadPoolExecutor(workers) as pool:
        tasks = [
            pool.submit(inspect, url, name, r) for name, r in entry["files"].items()
        ]
        records = dict(t.result() for t in tasks)
    return {"repo": repo, "revision": rev, "files": records}


def summarise(entry, result):
    assert result["repo"] == entry["repo"]
    assert result["revision"] == entry["revision"]
    assert set(result["files"]) == set(entry["files"])
    totals = Counter()
    for name, info in result["files"].items():
        catalogue_row = entry["files"][name]
        assert set(info["parts"]) == set(catalogue_row["parts"]) <= set(PARTS)
        assert all(isinstance(n, int) and n >= 0 for n in info["parts"].values())
        assert 10 < info["header"] <= LIMIT + 8
        assert sum(info["parts"].values()) + info["header"] == catalogue_row["bytes"]
        if len(info["parts"]) > 1:
            assert re.fullmatch("[a-f0-9]{64}", info["header_sha256"])
        totals.update(info["parts"])
        totals["headers"] += info["header"]
    return {
        "repo": entry["repo"],
        "files": len(result["files"]),
        **{k + "_bytes": totals[k] for k in (*PARTS, "headers")},
        "total_bytes": sum(totals.values()),
        "text_gib": round(totals["text"] / catalogue.GIB, 4),
        "ple_gib": round(totals["ple"] / catalogue.GIB, 4),
    }


def main(out, refresh):
    items = json.loads((HERE / "catalogue.json").read_text())
    records = HERE / "payload.json"
    if refresh:
        fresh = []
        for entry in items:
            fresh.append(measure(entry))
            print("Metadata verified", entry["repo"], flush=True)
        records.write_text(json.dumps(fresh, indent=2) + "\n")
    payload = json.loads(records.read_text())
    rows = [summarise(x, y) for x, y in zip(items, payload, strict=True)]
    with (out / "payload.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["repo"], row["text_gib"], row["ple_gib"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh", action="store_true", help="Request only header ranges from the Hub"
    )
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled")
    try:
        main(args.out, args.refresh)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Metadata request failed with HTTP {exc.code}") from None
