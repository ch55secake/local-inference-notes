"""Account for two terminals on a shared worker, including resets and cooling."""

import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median

import elapsed
import pair_large
import pair_long
import pair_repeat
import pair_trial
from report import require

HERE = Path(__file__).resolve().parent
NAMES = {
    "pair": ("focus-pair", "pair-reverse"),
    "long": ("long-pair0", "long-pair1"),
    "large": ("pair-large0", "pair-large1"),
    "repeat": ("pair-confirm0", "pair-confirm1"),
}
CLIENT = "adcb4358e6851c370dba2c95c4ced5a63c8b6cef1d3232ca2f667afd4be792f7"


def receipts(folder, stem):
    manifest = json.loads((HERE / "snapshots/manifests.json").read_text())["focus-pair"]
    require(
        (folder / "manifest.txt").read_text() == manifest + "  SHA256SUMS\n",
        folder.name,
    )
    expect = [CLIENT + "  ask9.py"]
    drivers = ["pair_trial.py", "history_trial.py"]
    if stem != "pair":
        drivers.append("pair_long.py")
    if stem.endswith("large") or stem == "repeat":
        drivers.append("pair_large.py")
    if stem == "repeat":
        drivers.append("pair_repeat.py")
    for name in drivers:
        expect.append(
            sha256((HERE / name).read_bytes()).hexdigest() + "  ../probe/" + name
        )
    require(
        (folder / f"{stem}.check").read_text().splitlines() == expect,
        "terminal drivers",
    )


def scan(folder, replica, stem="pair"):
    base = stem.removeprefix("partial-")
    interrupted = {"partial-long": 24, "partial-large": 30}.get(stem)
    require((stem in NAMES or interrupted) and 0 <= replica <= 1, stem)
    receipts(folder, stem)
    design = {"pair": pair_trial, "large": pair_large, "repeat": pair_repeat}.get(
        base, pair_long
    )

    def it(file):
        return iter((folder / file).read_text().splitlines())

    records = map(json.loads, it(f"{stem}.jsonl"))
    gaps = iter(elapsed.read_checks(folder / f"{stem}.gaps", require))
    signals = it(f"{stem}.before")
    active = it(f"{stem}.after")
    previous = 0
    for block in (0, 1) if stem == "pair" else (0,):
        keep = block ^ replica
        docs = design.files(block)
        histories = {n: [] for n in docs}
        for index, (size, step, kind, reset, prompt, answer) in enumerate(
            design.plan(block)
        ):
            key = f"pair-{replica}-{block}-{index}"
            if index == interrupted:
                case, action, stamp = (folder / "hold.txt").read_text().strip().split()
                gap = next(gaps)
                cause = (folder / "cause.txt").read_text().strip()
                stopped = datetime.fromisoformat(
                    cause.removesuffix(" build worker started")
                )
                delay = (datetime.fromisoformat(stamp) - stopped).total_seconds()
                require(
                    case == gap.case == key
                    and action == "hold"
                    and cause.endswith(" build worker started")
                    and 0 <= delay <= gap.seconds + 1,
                    "interrupted terminal block",
                )
                break
            gap, r = next(gaps), next(records)
            history = histories[size]
            band = 65536 if base in ("large", "repeat") else size
            if reset:
                history.clear()
            require(
                r["case"] == gap.case == key
                and (
                    r["replica"],
                    r["block"],
                    r["keep"],
                    r["size"],
                    r["step"],
                    r["kind"],
                    r["reset"],
                )
                == (replica, block, keep, size, step, kind, reset)
                and (r["prompt"], r["expected"]) == (prompt, answer)
                and r["document"]
                == pair_trial.history_trial.digest(docs[size][0].removesuffix("\n\n"))
                and r["history"] == pair_trial.history_hash(history),
                key,
            )
            require(
                previous <= gap.start <= gap.start + gap.seconds <= r["start"] + 0.00001
                and abs(r["start"] - gap.start - r["checks_s"]) < 0.01
                and gap.seconds <= r["checks_s"] + 0.00001
                and 0
                < r["first_token_ms"]
                <= r["first_text_ms"]
                <= 1000 * r["client_s"] + 1
                and r["client_s"] <= r["end"] - r["start"] + 0.001
                and r["end"] > r["start"]
                and r["finish"] in ("stop", "length")
                and 0 < r["output"] <= design.LIMIT
                and r["reply"].strip()
                and 0 <= r["reused"] < r["input"]
                and r["reused"] % 64 == 0
                and band - 2048 < r["input"] < band + 4096
                and (kind != "open" or r["reused"] == 0),
                key,
            )
            previous = r["end"]
            mark = 0
            intact = mask = moved = alive = found = refreshed = None
            if not history:
                flag, n, mark, match, mask, pages, intact, moved = map(
                    int, next(signals).split()
                )
                require(
                    (flag, n, match) == (keep, r["input"], r["reused"])
                    and 0 < n - mark < 256
                    and mark % 64 == 0
                    and pages == (mark - 1) // 576
                    and 0 <= intact <= pages
                    and mask in range(4)
                    and 0 <= moved <= 4
                    and (
                        not moved
                        or (keep and match >= mark and mask == 3 and pages == intact)
                    ),
                    key,
                )
            if keep and 16384 <= r["input"] <= 68608:
                n, point, found, alive, refreshed = map(int, next(active).split())
                require(
                    (n, point) == (r["input"], mark)
                    and (not found or (0 <= mark - found < 1152 and found % 64 == 0))
                    and 0 <= alive <= 2
                    and 0 <= refreshed <= 246
                    and bool(alive) == bool(refreshed),
                    key,
                )
            history.extend((prompt, r["reply"]))
            yield {
                **r,
                "gap_start": gap.start,
                "cooling": gap.seconds if gap.waits else 0,
                "boundary": mark,
                "intact": intact,
                "mask": mask,
                "moved": moved,
                "alive": alive,
                "found": found,
                "refreshed": refreshed,
                "correct": None
                if answer is None
                else int(r["finish"] == "stop" and r["reply"].strip() == answer),
            }
    for seq in (records, gaps, signals, active):
        require(next(seq, None) is None, "terminal trailing data")


def match(runs):
    for left, right in zip(*runs, strict=True):
        a, b = sorted([left, right], key=lambda x: x["keep"])
        require(
            (a["keep"], b["keep"]) == (0, 1)
            and all(
                a[k] == b[k]
                for k in (
                    "block",
                    "size",
                    "kind",
                    "step",
                    "reset",
                    "prompt",
                    "expected",
                    "document",
                )
            ),
            a["case"],
        )
        same = a["history"] == b["history"]
        require(not same or a["input"] == b["input"], a["case"])
        yield {
            "block": a["block"],
            "size": 65536 if a["size"] in ("A", "B") else a["size"],
            "file": a["size"],
            "kind": a["kind"],
            "step": a["step"],
            "reset": int(a["reset"]),
            "same_history": int(same),
            "same_reply": int((a["reply"], a["finish"]) == (b["reply"], b["finish"])),
            **{
                policy + "_" + k: r[k]
                for policy, r in (("usual", a), ("priority", b))
                for k in (
                    "replica",
                    "input",
                    "reused",
                    "output",
                    "correct",
                    "first_text_ms",
                    "client_s",
                    "boundary",
                    "intact",
                    "mask",
                    "moved",
                    "alive",
                    "found",
                    "refreshed",
                )
            },
        }


def summary(rows):
    for block in (0, 1, "all") if any(r["block"] == 1 for r in rows) else ("all",):
        for keep in (0, 1):
            stream = [
                r
                for r in rows
                if r["keep"] == keep and (block == "all" or r["block"] == block)
            ]
            opens = [r for r in stream if r["kind"] == "open"]
            warm = [r for r in stream if r["kind"] != "open"]
            resets = [r for r in warm if r["reset"]]
            writes = [r for r in warm if r["kind"] == "write"]
            tickets = [r for r in stream if r["expected"] is not None]
            yield {
                "block": block,
                "policy": "priority" if keep else "usual",
                "replica": stream[0]["replica"]
                if len({r["replica"] for r in stream}) == 1
                else "both",
                "requests": len(stream),
                "opens": len(opens),
                "reloads": sum(r["reused"] == 0 for r in warm),
                "reset_misses": sum(r["reused"] == 0 for r in resets),
                "tickets": len(tickets),
                "correct": sum(r["correct"] for r in tickets),
                "reset_first_ms": median(r["first_text_ms"] for r in resets),
                "warm_first_s": round(sum(r["first_text_ms"] for r in warm) / 1000, 3),
                "writing_tokens": sum(r["output"] for r in writes),
                "capped": sum(r["finish"] == "length" for r in writes),
                "opens_s": round(sum(r["client_s"] for r in opens), 3),
                "warm_s": round(sum(r["client_s"] for r in warm), 3),
                "total_s": round(sum(r["client_s"] for r in stream), 3),
                "cool_s": round(sum(r["cooling"] for r in stream), 3),
                "elapsed_s": round(
                    sum(
                        batch[-1]["end"] - batch[0]["gap_start"]
                        for i in (0, 1)
                        if (batch := [r for r in stream if r["block"] == i])
                    ),
                    3,
                ),
            }


def replay(root, stem):
    names = NAMES[stem]
    runs = []
    for i, name in enumerate(names):
        if (root / name / f"{stem}.jsonl").exists():
            runs.append(list(scan(root / name, i, stem)))
    if len(runs) != 2:
        return [], []
    return list(match(runs)), list(summary(runs[0] + runs[1]))


def tables(root, destination, csv_file):
    for folder, replica, stem, count in (
        ("focus-pair", 0, "long", 24),
        ("pair-large1-build", 1, "large", 30),
    ):
        cut = "partial-" + stem
        if not (root / folder / (cut + ".jsonl")).exists():
            continue
        partial = list(scan(root / folder, replica, cut))
        require(len(partial) == count, "interrupted block size")
        finished = root / NAMES[stem][replica]
        if (finished / (stem + ".jsonl")).exists():
            complete = list(scan(finished, replica, stem))
            for saved, repeated in zip(partial, complete[:count], strict=True):
                require(
                    all(
                        saved[k] == repeated[k]
                        for k in (
                            "case",
                            "document",
                            "history",
                            "input",
                            "output",
                            "reused",
                            "reply",
                            "finish",
                        )
                    ),
                    "repeated prefix " + saved["case"],
                )
    for stem, prefix in (
        ("pair", "two_files"),
        ("long", "two_files_long"),
        ("large", "two_files_large"),
        ("repeat", "two_files_repeat"),
    ):
        matches, totals = replay(root, stem)
        if matches:
            csv_file(destination / f"{prefix}.csv", matches)
            csv_file(destination / f"{prefix}_summary.csv", totals)
