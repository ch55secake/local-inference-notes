"""Build the comparison tables and standalone reply viewer using Python 3.10+."""

import csv
import datetime as dt
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

from sample import prompts
from tasks import check, tests

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
RUNS = {
    "bref": "Steady first run",
    "bsmall": "9B four drafts, 64K",
    "bprobe": "9B five drafts",
    "bfly": "9B six drafts, FLy",
    "btight": "9B four drafts, 48K",
    "fbase": "4B trial",
    "bret": "Steady repeat",
    "qs9a": "Swift 9B",
    "qs4a": "Swift 4B",
}
SETS = {
    "ess": "essays",
    "fix": "fixed",
    "joint": "unseen",
    "fresh": "mixed",
    "extra": "essays",
    "trace": "unseen",
    "wide": "mixed",
}
LABELS = {
    "ess": "Six full essays",
    "fresh": "12 mixed prompts",
    "joint": "18 new prompts",
    "fix": "Six 256-token prefixes",
}
FINAL = ["bret", "qs9a", "qs4a"]


def read(name):
    f = DATA / name
    if not f.exists():
        return []
    return list(map(json.loads, f.read_text().splitlines()))


def save(name, rows):
    if rows:
        with (HERE / name).open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def timing(r):
    visible = r["visible_chunks_ms"]
    steps = r["chunks"]
    assert visible[0] == r["visible_ms"] and visible[-1] <= r["e2e_ms"]
    assert all(t <= u and n < m for (t, n), (u, m) in pairwise(steps))
    assert steps[-1][1] == r["generated"]
    decode_num = r["generated"] - steps[0][1]
    decode_ms = steps[-1][0] - steps[0][0]
    if decode_ms:
        assert abs(r["decode_tps"] - 1000 * decode_num / decode_ms) < 0.0001
    gaps = [b - a for a, b in pairwise(visible)]
    return {
        "tokens": r["generated"],
        "first_ms": round(visible[0], 2),
        "prefill_ms": round(r["prefill_ms"], 2),
        "ms": r["e2e_ms"],
        "decode_tps": round(r["decode_tps"], 2) if r["decode_tps"] else None,
        "decode_tokens": decode_num,
        "decode_ms": round(decode_ms, 4),
        "gap_ms": round(max(gaps, default=0), 2),
        "gaps_over_100ms": sum(x > 100 for x in gaps),
        "words": len(r["reply"].split()),
        "finish": r["finish"],
        "sha256": hashlib.sha256(r["reply"].encode()).hexdigest(),
    }


def summarize(rows):
    seconds = sum(r["ms"] for r in rows) / 1000
    tokens = sum(r["tokens"] for r in rows)
    return {
        "replies": len(rows),
        "complete": sum(r["finish"] == "stop" for r in rows),
        "tokens": tokens,
        "seconds": round(seconds, 4),
        "total_tps": round(tokens / seconds, 2),
        "pooled_stream_tps": round(
            1000
            * sum(r["decode_tokens"] for r in rows)
            / sum(r["decode_ms"] for r in rows),
            2,
        ),
        "median_first_ms": round(median(r["first_ms"] for r in rows), 2),
        "median_prefill_ms": round(median(r["prefill_ms"] for r in rows), 2),
        "max_gap_ms": max(r["gap_ms"] for r in rows),
        "gaps_over_100ms": sum(r["gaps_over_100ms"] for r in rows),
        "total_words": sum(r["words"] for r in rows),
    }


def drafting(rows):
    # Token counts come from the client. The engine can verify extra tokens
    # at the end of the final block, beyond EOS or the chosen length cap.
    names = ("draft_steps", "drafted", "accepted", "tokens_per_step", "ms_per_step")
    if "counts" not in rows[0]:
        return dict.fromkeys(names)
    counts = [r["counts"] for r in rows]
    assert all(c["request_prefill_time_seconds_count"] == 1 for c in counts)
    assert all(0 <= c["accepted_tokens"] <= c["draft_tokens"] for c in counts)
    steps, drafted, accepted = [
        int(sum(c[k] for c in counts))
        for k in ("drafts", "draft_tokens", "accepted_tokens")
    ]
    span = sum(x["chunks"][-1][0] - x["chunks"][0][0] for x in rows)
    after_first = sum(x["generated"] - x["chunks"][0][1] for x in rows)
    return dict(
        zip(
            names,
            [
                steps,
                drafted,
                accepted,
                round(after_first / steps, 3),
                round(span / steps, 3),
            ],
            strict=True,
        )
    )


def compare(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        for key in ["case", "messages", "seed", "limit", "temperature", "input_tokens"]:
            assert x[key] == y[key], (key, x.get(key), y.get(key))
    return {
        "equal_text": sum(x["reply"] == y["reply"] for x, y in zip(a, b)),
        "faster_replies": sum(y["e2e_ms"] < x["e2e_ms"] for x, y in zip(a, b)),
        "faster_streams": sum(
            (y["decode_tps"] or 0) > (x["decode_tps"] or 0) for x, y in zip(a, b)
        ),
    }


def boot(tag):
    startup = read(tag + ".startup")
    assert startup[-1]["phase"] == "ready"
    birth = startup[0]["api"]["born"]
    lines = list(csv.reader((DATA / (tag + ".power")).read_text().splitlines()))
    # The host was on UTC. Use only GPU samples fully inside an essay.
    histories = read(tag + "ess.jsonl")
    chat = []
    for row in lines:
        at = (
            dt.datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
            .replace(tzinfo=dt.timezone.utc)
            .timestamp()
        )
        if any(r["epoch"] <= at <= r["epoch"] + r["e2e_ms"] / 1000 for r in histories):
            chat.append(int(row[3]))
    assert chat
    # Startup phases use the monotonic process clock.
    ready = startup[-1]["mono"] - birth
    device = [int(r[3]) for r in lines]
    times = {}
    for s in startup:
        if s.get("phase"):
            times.setdefault(s["phase"], s["mono"] - birth)
    gpu = [
        int(r[1])
        for r in csv.reader((DATA / (tag + ".startup-gpu")).read_text().splitlines())
    ]
    return {
        "server": tag,
        "launch_s": round(ready, 2),
        "first_load_sample_s": round(times.get("load", 0), 2),
        "first_gpu_phase_s": round(times.get("gpu", 0), 2),
        "host_gib_at_ready": round(startup[-1]["current"] / 2**30, 3),
        "high_gib": startup[-1]["high"] // 2**30,
        "max_swap_mib": max(s["swap.current"] for s in startup) // 2**20,
        "launch_vram_mib": max(gpu),
        "essay_mib": max(chat),
        "max_device_mib": max(device),
        "peak_temp_c": max(float(r[4]) for r in lines),
        "thermal_samples": sum(r[-1].strip() == "Active" for r in lines),
        "samples": len(lines),
    }


def verify_cli(tag):
    rows = read(tag + ".cli")
    if not rows:
        return []
    assert len(rows) == 4
    for i, x in enumerate(rows):
        trace = read(tag + ("extra" if x["quick"] else "ess") + ".jsonl")[i % 2]
        assert x["case"] == trace["case"] and x["generated"] == trace["generated"]
        assert x["reply"] == trace["reply"]
    modes = read(tag + ".modes")
    assert len(modes) == 7
    a, b, c, d, e, f, g = modes
    assert (
        a["reply"] == c["reply"] == g["reply"]
        and d["reply"] == e["reply"]
        and b["reply"] == f["reply"] != a["reply"]
    )
    return [
        dict(server=tag, **{k: v for k, v in r.items() if k not in ("stderr", "reply")})
        for r in rows
    ]


def check_final_measurements():
    kinds = {
        "ess": "chsmbj",
        "extra": "chsmbj",
        "joint": "unseen",
        "trace": "unseen",
        "fresh": "fresh",
        "wide": "fresh",
        "fix": "fixed",
    }
    for tag in FINAL:
        assert (DATA / (tag + ".meta")).exists()
        assert len(read(tag + "long.jsonl")) == 16
        assert len(read(tag + "aux.jsonl")) == 60
        if tag != "bret":
            assert len(read(tag + "grid.jsonl")) == 30
            assert len(read(tag + ".cli")) == 4
        for ext, kind in kinds.items():
            if tag == "bret" and ext in {"extra", "wide", "trace"}:
                continue
            records = read(tag + ext + ".jsonl")
            for r, expected in zip(records, prompts(kind), strict=True):
                c, text, temp, seed, cap = expected
                assert r["case"] == c and not r["cached"]
                assert r["messages"] == [{"role": "user", "content": text}]
                assert (r["temperature"], r["seed"], r["limit"]) == (temp, seed, cap)
                if ext == "fix":
                    assert r["generated"] == 256 and r["finish"] == "length"
                else:
                    assert r["finish"] == "stop"


def main():
    check_final_measurements()
    timing_rows = []
    summary = []
    quality = []
    lengths = []
    boots = []
    cli = []
    panels = {}
    for tag in RUNS:
        if not (DATA / (tag + ".meta")).exists():
            continue
        boots.append(boot(tag))
        cli.extend(verify_cli(tag))
        for ext, work in SETS.items():
            rows = read(tag + ext + ".jsonl")
            if not rows:
                continue
            assert (
                len(rows) == {"essays": 6, "unseen": 18, "mixed": 12, "fixed": 6}[work]
            )
            use_quick = ext in ("extra", "wide", "trace")
            if tag in FINAL:
                assert all(bool(r.get("quick")) == use_quick for r in rows)
            arm = tag + ("-quick" if use_quick else "")
            measures = list(map(timing, rows))
            timing_rows.extend(
                dict(profile=arm, suite=work, case=r["case"], **m)
                for r, m in zip(rows, measures)
            )
            base_ext = {"extra": "ess", "trace": "joint", "wide": "fresh"}.get(ext, ext)
            base = read("bret" + base_ext + ".jsonl") or read(
                "bref" + base_ext + ".jsonl"
            )
            comp = (
                compare(base, rows)
                if base
                else {"equal_text": "", "faster_replies": "", "faster_streams": ""}
            )
            summary.append(
                dict(
                    profile=arm,
                    suite=work,
                    **summarize(measures),
                    **comp,
                    **drafting(rows),
                )
            )
            if tag in FINAL:
                panel = panels.setdefault(
                    base_ext, {"title": LABELS[base_ext], "items": [], "series": {}}
                )
                if not panel["items"]:
                    panel["items"] = [r["messages"][-1]["content"] for r in rows]
                panel["series"][arm] = [
                    {
                        "tokens": m["tokens"],
                        "first": m["first_ms"],
                        "gap": m["gap_ms"],
                        "ms": m["ms"],
                        "stream": m["decode_tps"],
                        "reply": r["reply"],
                        "finish": r["finish"],
                    }
                    for m, r in zip(measures, rows)
                ]
        for ext in ("aux", "grid"):
            data = read(tag + ext + ".jsonl")
            for temp in sorted({r["temperature"] for r in data}):
                subset = [r for r in data if r["temperature"] == temp]
                assert len(subset) == 30
                for i, (r, (task, prompt, target)) in enumerate(
                    zip(subset, tests(), strict=True)
                ):
                    assert (
                        r["case"] == i and r["task"] == task and r["target"] == target
                    )
                    assert r["messages"] == [{"role": "user", "content": prompt}]
                    assert r["seed"] == 44201 + i
                assert all(
                    r["correct"]
                    == (check(r["reply"], r["target"]) and r["finish"] == "stop")
                    for r in subset
                )
                tasks = {
                    k: sum(x["correct"] for x in subset if x["task"] == k)
                    for k in sorted({r["task"] for r in subset})
                }
                quality.append(
                    dict(
                        profile=tag + ("-quick" if ext == "grid" else ""),
                        temperature=temp,
                        n=len(subset),
                        correct=sum(tasks.values()),
                        **tasks,
                    )
                )
        length = read(tag + "long.jsonl")
        for n in sorted({r["input_tokens"] for r in length}):
            group = [r for r in length if r["input_tokens"] == n]
            lengths.append(
                {
                    "server": tag,
                    "tokens": n,
                    "n": len(group),
                    "prefill_ms": round(median(r["prefill_ms"] for r in group), 2),
                    "first_ms": round(median(r["visible_ms"] for r in group), 2),
                }
            )
    for name, rows in (
        ("timings", timing_rows),
        ("summary", summary),
        ("startup", boots),
        ("checks", quality),
        ("client", cli),
        ("prefill", lengths),
    ):
        save(name + ".csv", rows)
    template = HERE / "reader.template"
    if template.is_file():
        data = json.dumps(panels, ensure_ascii=True, separators=(",", ":")).replace(
            "<", "\\u003c"
        )
        (HERE / "compare.html").write_text(
            template.read_text().replace("@@DATA@@", data)
        )
    print(
        f"Verified {len(timing_rows)} timed replies, {len(boots)} launches, {sum(q['n'] for q in quality)} task checks and {len(cli)} CLI requests."
    )


if __name__ == "__main__":
    main()
