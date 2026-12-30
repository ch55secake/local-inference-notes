"""Recompute the context-window comparisons from isolated request traces."""

import argparse
import csv
import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path
from statistics import median

from control import REFERENCE
from probe import check, daily, messages

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BACKENDS = ("fa2", "triton", "fi", "mix3", "aligned", "int8a", "tuned", "expanded")
BRANCHES = ("mix3", "fine", "coarse", "aligned")


def read(folder, stem):
    path = DATA / folder / (stem + ".trace")
    return list(map(json.loads, path.read_text().splitlines()))


def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent trace: {label}")


def load(folder, stem):
    rows = read(folder, stem)
    require(rows, (folder, stem))
    last = 0
    for r in rows:
        name = (folder, stem, r.get("case"))
        require(last <= r["start"] < r["end"], name)
        last = r["end"]
        require(abs(1000 * (r["end"] - r["start"]) - r["e2e_ms"]) < 0.001, name)
        chunks = r["chunks"]
        visible = r["visible_chunks_ms"]
        require(
            0
            < chunks[0][0]
            == r["first_token_ms"]
            <= r["visible_ms"]
            == visible[0]
            <= visible[-1]
            <= r["e2e_ms"],
            name,
        )
        require(
            r["finish"] in {"stop", "length"}
            and chunks[-1][1] == r["generated"] <= r["limit"],
            name,
        )
        require(all(y[0] >= x[0] and y[1] > x[1] for x, y in pairwise(chunks)), name)
        gap = max((b - a for a, b in pairwise(visible)), default=0)
        require(abs(gap - r["max_gap_ms"]) < 0.0001, name)
        if len(chunks) > 1:
            rate = (
                1000 * (chunks[-1][1] - chunks[0][1]) / (chunks[-1][0] - chunks[0][0])
            )
            require(math.isclose(rate, r["decode_tps"]), name)
        ct = r["counts"]
        require(
            ct["request_prefill_time_seconds_count"] == 1
            and ct["draft_tokens"] == ct["verified_tokens"],
            name,
        )
        require(ct["draft_tokens"] == ct["drafts"] * r.get("drafts", r.get("k")), name)
        if folder == "stride":
            require(not r["quick"] and not r["cached"] and r["isolated"], name)
            r["reused"] = 0
            r["prefill_ms"] = 1000 * ct["request_prefill_time_seconds_sum"]
        else:
            require(ct["request_prompt_tokens_sum"] == r["input_tokens"], name)
            require(
                ct["request_prefill_kv_computed_tokens_sum"] + r["reused"]
                == r["input_tokens"],
                name,
            )
            require(
                r["cached"] == r["reused"] and 0 <= r["reused"] < r["input_tokens"],
                name,
            )
            require(
                math.isclose(
                    1000 * ct["request_prefill_time_seconds_sum"], r["prefill_ms"]
                ),
                name,
            )
            if r["expected"] is not None:
                require(
                    r["correct"]
                    == (r["finish"] == "stop" and check(r["reply"], r["expected"])),
                    name,
                )
    return rows


def speed(rows):
    return 1000 * sum(r["generated"] for r in rows) / sum(r["e2e_ms"] for r in rows)


def streaming(rows):
    tokens = sum(r["chunks"][-1][1] - r["chunks"][0][1] for r in rows)
    ms = sum(r["chunks"][-1][0] - r["chunks"][0][0] for r in rows)
    return 1000 * tokens / ms


def chats():
    baseline = load("stride", "final") + load("stride", "hold")
    for group in ("stride", *BACKENDS):
        rows = baseline if group == "stride" else load(group, "daily")
        for r, (key, txt, seed, cap, temp, _), b in zip(
            rows, daily(), baseline, strict=True
        ):
            expected = hashlib.sha256(
                json.dumps(messages(txt), ensure_ascii=False).encode()
            ).hexdigest()
            require(r["case"] == key.removeprefix(r.get("suite", "") + "-"), key)
            require((r["seed"], r["limit"], r["temperature"]) == (seed, cap, temp), key)
            require(
                (r.get("sha256", expected), r["input_tokens"])
                == (expected, b["input_tokens"])
                and b["prompt"] == txt,
                key,
            )
            require(not r["reused"], key)
        yield {
            "profile": group,
            "n": len(rows),
            "output": sum(r["generated"] for r in rows),
            "stopped": sum(r["finish"] == "stop" for r in rows),
            "identical": sum(
                r["reply"] == b["reply"] for r, b in zip(rows, baseline, strict=True)
            ),
            "seconds": sum(r["e2e_ms"] for r in rows) / 1000,
            "overall": speed(rows),
            "streaming": streaming(rows),
            "first_ms": median(r["visible_ms"] for r in rows),
            "prefill_ms": median(r["prefill_ms"] for r in rows),
            "max_gap_ms": max(r["max_gap_ms"] for r in rows),
        }


def copies():
    ref = load("control", "control")
    for group in ("control", "mix3", "tuned"):
        data = load(group, "control")
        require(len(data) == 12, group)
        for row, base in zip(data, ref, strict=True):
            for field in (
                "case",
                "sha256",
                "seed",
                "temperature",
                "input_tokens",
                "reply",
                "drafts",
                "generated",
                "limit",
                "size",
            ):
                require(row[field] == base[field], (group, field))
            require(row["correct"] and row["reply"].strip() == REFERENCE, group)
        for size in (0, 8192, 32768):
            for width in (4, 3):
                pair = [x for x in data if (x["size"], x["drafts"]) == (size, width)]
                require([r["rep"] for r in pair] == [0, 1], group)
                yield {
                    "profile": group,
                    "tokens": pair[0]["input_tokens"],
                    "width": width,
                    "output": pair[0]["generated"],
                    "first_streaming": pair[0]["decode_tps"],
                    "second_streaming": pair[1]["decode_tps"],
                    "streaming": streaming(pair),
                    "repeat_seconds": pair[1]["e2e_ms"] / 1000,
                }


def branches():
    for group in BRANCHES:
        rows = load(group, "branch")
        ref = read("mix3", "branch")
        require(len(rows) == 60, group)
        for r, b in zip(rows, ref, strict=True):
            for field in (
                "case",
                "sha256",
                "expected",
                "seed",
                "temperature",
                "limit",
                "input_tokens",
            ):
                require(r[field] == b[field], (group, field))
        for kind in ("read", "another", "later", "revised", "original"):
            part = [r for r in rows if r["kind"] == kind]
            require(len(part) == 12, group)
            yield {
                "profile": group,
                "turn": kind,
                "n": len(part),
                "correct": sum(r["correct"] for r in part),
                "hits": sum(r["reused"] > 0 for r in part),
                "median_reuse": median(r["reused"] for r in part),
                "median_first_ms": median(
                    r["visible_ms"] + r.get("hint_ms", 0) for r in part
                ),
                "total_seconds": sum(r["e2e_ms"] + r.get("hint_ms", 0) for r in part)
                / 1000,
            }


def windows():
    for group in BACKENDS:
        stems = ["a", "long"] if group in ("fa2", "aligned") else ["a"]
        if group in ("int8a", "expanded"):
            stems.append("native")
        for stem in stems:
            rows = load(group, stem)
            ref = read("fa2" if stem != "native" else "int8a", stem)
            for r, b in zip(rows, ref, strict=True):
                for field in (
                    "sha256",
                    "case",
                    "limit",
                    "input_tokens",
                    "expected",
                    "seed",
                    "drafts",
                    "temperature",
                ):
                    require(r[field] == b[field], (group, stem, field))
            sizes = (3072, 8192, 16384, 32768) if stem == "a" else (65536, 130048)
            if stem == "native":
                sizes = (260096,)
                require(len(rows) == 4 and rows[-1]["limit"] == 192, "native")
            require(len(rows) == 4 * len(sizes), stem)
            for n in sizes:
                first, a, b, note = [r for r in rows if r["size"] == n]
                require(
                    first["input_tokens"] == n and not first["reused"], first["case"]
                )
                require(all(r["correct"] is not None for r in (first, a, b)), n)
                require(
                    [r["case"] for r in (first, a, b, note)]
                    == [f"{n}-{x}" for x in ("willow", "amber", "harbour", "note-4")],
                    n,
                )
                require(note["input_tokens"] == n + 7 and note["drafts"] == 4, n)
                require(a["input_tokens"] == b["input_tokens"] == n - 1, n)
                yield {
                    "profile": group,
                    "input": n,
                    "correct": sum(r["correct"] for r in (first, a, b)),
                    "prefill_s": first["prefill_ms"] / 1000,
                    "first_s": first["visible_ms"] / 1000,
                    "first_token_s": first["first_token_ms"] / 1000,
                    "min_reuse": min(r["reused"] for r in (a, b)),
                    "cached_ms": median(r["visible_ms"] for r in (a, b)),
                    "cached_prefill_ms": median(r["prefill_ms"] for r in (a, b)),
                    "note_first_ms": note["visible_ms"],
                    "note_tokens": note["generated"],
                    "note_streaming": note["decode_tps"],
                    "note_overall": speed([note]),
                    "max_note_gap_ms": note["max_gap_ms"],
                    "finish": note["finish"],
                }


def audits():
    ref = load("control", "audit0") + load("control", "audit479")
    require(len(ref) == 60, "audit length")
    for group in ("control", "mix3", "aligned", "int8a", "tuned", "expanded"):
        rows = load(group, "audit0") + load(group, "audit479")
        for r, b in zip(rows, ref, strict=True):
            for field in (
                "sha256",
                "case",
                "temperature",
                "expected",
                "seed",
                "drafts",
                "limit",
            ):
                require(r[field] == b[field], (group, field))
        yield {
            "profile": group,
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "agreed": sum(
                r["correct"] == b["correct"] for r, b in zip(rows, ref, strict=True)
            ),
            "identical": sum(
                r["reply"] == b["reply"] for r, b in zip(rows, ref, strict=True)
            ),
            "stopped": sum(r["finish"] == "stop" for r in rows),
        }


def matched(profile="aligned"):
    from holdout import plan

    data = load(profile, "holdout")
    if profile != "aligned":
        for a, b in zip(data, read("aligned", "holdout"), strict=True):
            for field in (
                "case",
                "sha256",
                "seed",
                "temperature",
                "limit",
                "input_tokens",
                "expected",
                "tail_tokens",
                "salt",
                "drafts",
            ):
                require(a[field] == b[field], (profile, field))
    require(len(data) == 48, "holdout size")
    for i, n, extra, order in plan():
        both = {}
        for j, enabled in enumerate(order):
            u = 4 * i + 2 * j
            first, second = data[u : u + 2]
            for row, kind in ((first, "first"), (second, "second")):
                require(
                    row["case"] == f"{i}-{int(enabled)}-{kind}"
                    and row["salt"] == f"compare-{i}-{int(enabled)}",
                    i,
                )
                require(
                    (row["size"], row["extra"], row["marked"]) == (n, extra, enabled), i
                )
                require(bool(row["tail_tokens"]) == enabled, i)
            require(first["reused"] == 0, i)
            both[enabled] = [first, second]
        for a, b in zip(both[False], both[True], strict=True):
            for field in (
                "sha256",
                "input_tokens",
                "seed",
                "temperature",
                "limit",
                "expected",
                "drafts",
            ):
                require(a[field] == b[field], (i, field))
        out = {"pair": i, "size": n, "extra": extra, "hint_first": int(order[0])}
        for label, enabled in (("plain", False), ("hint", True)):
            f, s = both[enabled]
            out.update(
                {
                    f"{label}_read_ms": f["visible_ms"] + f["hint_ms"],
                    f"{label}_next_ms": s["visible_ms"] + s["hint_ms"],
                    f"{label}_reused": s["reused"],
                    f"{label}_both_s": sum(r["e2e_ms"] + r["hint_ms"] for r in (f, s))
                    / 1000,
                    f"{label}_correct": int(f["correct"]) + int(s["correct"]),
                }
            )
        yield out


def books():
    import re

    from codebook import QUESTIONS, bundle

    for group in ("control", "aligned", "expanded"):
        raw = json.loads((DATA / group / "book.json").read_text())
        require(raw["sha256"] == hashlib.sha256(bundle().encode()).hexdigest(), group)
        require(raw["requests"] == len(QUESTIONS), group)
        stderr = raw["stderr"]
        records = re.findall(r"([\d,]+) input tokens, ([\d,]+) reused\.", stderr)
        first = [
            int(x)
            for x in re.findall(r"^(\d+) ms to first text,", stderr, re.MULTILINE)
        ]
        stopped = re.findall(r"finish (stop|length)", stderr)
        lines = raw["stdout"].splitlines()
        pos = -1
        for j, ((question, target), (tokens, reuse), elapsed, reason) in enumerate(
            zip(QUESTIONS, records, first, stopped, strict=True)
        ):
            # The CLI saved one continuous stdout. The nine answer keys are
            # distinct. Count only whole lines in order. Preserve both verbose
            # responses in the raw transcript for inspection.
            matched = target in lines and reason == "stop"
            if matched:
                require(
                    lines.count(target) == 1 and lines.index(target) > pos, question
                )
                pos = lines.index(target)
            yield {
                "profile": group,
                "question": j + 1,
                "target": target,
                "whole_line": int(matched),
                "input": int(tokens.replace(",", "")),
                "reused": int(reuse.replace(",", "")),
                "first_ms": elapsed,
                "finish": reason,
                "session_seconds": raw["elapsed"],
            }


def telemetry():
    for path in sorted(DATA.glob("*/*.gpu")):
        with path.open() as stream:
            records = list(csv.reader(stream, skipinitialspace=True))
        samples = records[1:]
        require(all(len(s) == 8 for s in samples) and samples, path)
        yield {
            "profile": path.parent.name,
            "run": path.stem,
            "samples": len(samples),
            "peak_mib": max(int(s[1]) for s in samples),
            "min_free_mib": min(int(s[2]) for s in samples),
            "peak_c": max(float(s[3]) for s in samples),
            "peak_watts": max(float(s[4]) for s in samples),
            "thermal_slowdown_samples": sum(s[7] != "Not Active" for s in samples),
        }


def followup_summary(profile="aligned"):
    from random import Random
    from statistics import quantiles

    pairs = list(matched(profile))

    def saved(rows):
        return 100 * (
            1
            - sum(r["hint_both_s"] for r in rows) / sum(r["plain_both_s"] for r in rows)
        )

    rng = Random(56192)
    sample = [saved(rng.choices(pairs, k=len(pairs))) for _ in range(10000)]
    low, *_, high = quantiles(sample, n=40, method="inclusive")
    for arm in ("plain", "hint"):
        yield {
            "arm": arm,
            "files": len(pairs),
            "hits": sum(r[arm + "_reused"] > 0 for r in pairs),
            "correct": sum(r[arm + "_correct"] for r in pairs),
            "first_ms": median(r[arm + "_read_ms"] for r in pairs),
            "next_ms": median(r[arm + "_next_ms"] for r in pairs),
            "total_s": sum(r[arm + "_both_s"] for r in pairs),
            "saving_pct": saved(pairs) if arm == "hint" else 0,
            "low_pct": low if arm == "hint" else 0,
            "high_pct": high if arm == "hint" else 0,
        }


def interactions():
    for stem in ("essay", "turns", "width"):
        rows = load("aligned", stem)
        require(len(rows) == {"essay": 4, "turns": 6, "width": 14}[stem], stem)
        for r in rows:
            yield {
                "workload": stem,
                "case": r["case"],
                "input": r["input_tokens"],
                "reuse": r["reused"],
                "prefill_ms": r["prefill_ms"],
                "first_ms": r["visible_ms"],
                "seconds": r["e2e_ms"] / 1000,
                "output": r["generated"],
                "drafts": r["drafts"],
                "streaming": r["decode_tps"],
                "overall": speed([r]),
                "longest_ms": r["max_gap_ms"],
                "finish": r["finish"],
                "correct": r["correct"],
            }


def short_prefills():
    data = read("stride", "prefill")
    require(len(data) == 6, "short prefill")
    for n in ("1024", "4000"):
        rows = [r for r in data if r["case"] == n]
        require(len(rows) == 3, n)
        for r in rows:

            def delta(field, r=r):
                return r["after"][field] - r["before"][field]

            require(delta("request_prompt_tokens_sum") == int(n), n)
            require(
                math.isclose(
                    1000 * delta("request_prefill_time_seconds_sum"), r["prefill_ms"]
                ),
                n,
            )
        yield {
            "input": n,
            "prefill_ms": median(r["prefill_ms"] for r in rows),
            "server_first_ms": median(r["engine_ttft_ms"] for r in rows),
        }


def kernels():
    raw = (DATA / "scan" / "timing.jsonl").read_text()
    data = [json.loads(line) for line in raw.splitlines()]
    require(len(data) == 234, "scan count")
    for size in (1536, 32768, 130048):
        for length in (1, 4, 5):
            subset = [r for r in data if r["context"] == size and r["length"] == length]
            require(len(subset) == (38 if length == 5 else 20), "scan configuration")
            seen = {}
            for r in subset:
                key = tuple(
                    r[k] for k in ("rows", "tile", "warps", "stages", "segments")
                )
                require(
                    len(r["us"]) == 5
                    and median(r["us"]) == r["median_us"]
                    and 0 <= r["max_abs"] < 0.01
                    and 0 <= r["relative"] < 0.02,
                    key,
                )
                seen.setdefault(key, []).append(r["median_us"])
            base = (0, 0, 0, 0, 16)
            require(
                len(seen[base]) == 2 and len(seen) == len(subset) - 1, (size, length)
            )
            choose = (32, 64, 4, 2, 32) if length == 5 else base
            default = median(seen[base])
            for k, values in sorted(seen.items()):
                yield {
                    "input": size,
                    "query": length,
                    "rows": k[0],
                    "tile": k[1],
                    "warps": k[2],
                    "stages": k[3],
                    "segments": k[4],
                    "selected": int(k == choose),
                    "measurements": len(values),
                    "us": median(values),
                    "stock_us": default,
                    "saving_pct": 100 * (1 - median(values) / default),
                }


def write(path, records):
    rows = list(records)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
            )


def check_unpack():
    records = [
        json.loads(line)
        for line in (DATA / "checkpack" / "timing.jsonl").read_text().splitlines()
    ]
    expected = [
        (layout, half, n)
        for layout in ("NHD", "HND")
        for half in (0, 1)
        for n in (1, 15, 16, 17, 1151, 1152, 1153, 5977, 6912)
    ]
    for r, case in zip(records, expected, strict=True):
        require(
            (r["layout"], r["half"], r["slots"]) == case and r["exact"] and r["tail"],
            case,
        )


def report(out):
    check_unpack()
    out.mkdir(exist_ok=True)
    write(out / "chats.csv", chats())
    write(out / "copies.csv", copies())
    write(out / "branches.csv", branches())
    write(out / "windows.csv", windows())
    write(out / "books.csv", books())
    write(out / "telemetry.csv", telemetry())
    write(out / "holdout.csv", matched())
    write(out / "audits.csv", audits())
    write(out / "paired.csv", followup_summary())
    write(out / "paired_int8.csv", followup_summary("expanded"))
    write(out / "holdout_int8.csv", matched("expanded"))
    write(out / "interactions.csv", interactions())
    write(out / "prefill.csv", short_prefills())
    write(out / "kernels.csv", kernels())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    report(p.parse_args().out)
