"""Wall time and explicit cooling gaps on Rake, including cross-process waits."""

import itertools
import json
import math
from typing import NamedTuple


class Check(NamedTuple):
    case: str
    initial: float
    final: float
    waits: int
    seconds: float
    start: float


def read_checks(path, require):
    checks = []
    for line in path.read_text().splitlines():
        case, high, low, n, sec, clock = line.split()
        r = Check(case, float(high), float(low), int(n), float(sec), float(clock))
        require(
            0 < r.initial < 80
            and 0 < r.final < 80
            and math.isfinite(r.start)
            and math.isfinite(r.seconds)
            and r.seconds >= r.waits >= 0
            and (
                (r.initial >= 67 and r.waits > 0 and r.final <= 52)
                or (r.initial < 67 and r.waits == 0 and r.initial == r.final)
            ),
            (path, case),
        )
        if checks:
            require(checks[-1].start + checks[-1].seconds <= r.start, (path, case))
        checks.append(r)
    require([r.case for r in checks[:2]] == ["0", "1"], "warmup")
    return checks[2:]


def measure(name, suite, policy, rows, checks, total, require):
    for i, (row, gap) in enumerate(zip(rows, checks, strict=True)):
        require(
            gap.case == row["case"]
            and gap.start + gap.seconds <= row["start"] + 0.00001
            and (not i or rows[i - 1]["end"] <= gap.start)
            and abs((row["end"] - row["start"]) * 1000 - row["e2e_ms"]) <= 0.0001,
            (name, suite, i),
        )
    # The hint for the first request was timed immediately before the
    # gate. Later hint calls are already in the measured interval.
    wall = rows[-1]["end"] - checks[0].start + rows[0].get("hint_ms", 0) / 1000
    active = total(rows)
    paused = sum(r.seconds for r in checks if r.waits)
    checking = sum(r.seconds for r in checks if not r.waits)
    other = wall - active - paused - checking
    require(other >= -0.0001, (name, suite, wall, other))
    return {
        "launch": name,
        "suite": suite,
        "policy": policy,
        "requests": len(rows),
        "requests_s": round(active, 4),
        "pauses": sum(r.waits > 0 for r in checks),
        "cooling_s": round(paused, 4),
        "other_checks_s": round(checking, 4),
        "remaining_s": round(other, 4),
        "elapsed_s": round(wall, 4),
    }


def summary(data, groups, total, require):
    series = {
        "history-opening": ("firstreads",),
        "spread-cut": ("prelude",),
        "spread1-build": ("partial1",),
        "history": ("rotation", "edits"),
        "grain": ("inputs",),
        "replay": ("main", "audit0", "audit479", "rotation"),
        "span": ("proposals",),
        "span8": ("proposals",),
        "backoff": ("fallback",),
        "backoff8": ("fallback",),
        "span13": ("fallback",),
        "steady13": ("fallback",),
        "byte13": ("fallback",),
        "hint7": ("fallback",),
        "turns": ("turns",),
        "dialogue": ("dialogue",),
        "roots": tuple(s for s in ("root49", "root65b") if ("roots", s) in groups),
        "output8": ("confirm", "practice"),
        "rows16": ("rows",),
        "offset64": ("offsets",),
        "offset32": ("offsets",),
        "offset16": ("offsets", "inputs"),
        "anchors-reverse": ("projects",),
        **{f"spread{i}": (f"shift{i}",) for i in range(3)},
        **{f"during{i}": (f"keep{i}",) for i in range(2)},
    }
    for p in sorted(data.glob("*/gaps.txt")):
        name = p.parent.name
        arm = "anchors" if name == "anchors-reverse" else name
        checks = read_checks(p, require)
        cuts = {
            "dialogue-build": "code-1-normal",
            "dialogue-build2": "65536-load-retain",
        }
        if name in cuts:
            completed = list(
                map(
                    json.loads,
                    (p.parent / "partial-dialogue.jsonl").read_text().splitlines(),
                )
            )
            require(
                len(checks) == len(completed) + 1 and checks[-1].case == cuts[name],
                name,
            )
            yield measure(
                name, "partial-dialogue", "all", completed, checks[:-1], total, require
            )
            continue
        suite_names = series[name]
        all_rows = [r for s in suite_names for r in groups[arm, s]]
        if name == "dialogue" and (p.parent / "history.jsonl").is_file():
            # The same worker served two client smoke tests, then four terminal
            # sessions. Their timings are in terminal_history.csv. Do not
            # charge these pauses to the preceding HTTP requests.
            tail = checks[len(all_rows) :]
            require([x.case for x in tail[:2]] == ["turn-cli-0", "turn-cli-1"], name)
            previous = None
            history = map(
                json.loads, (p.parent / "history.jsonl").read_text().splitlines()
            )
            for r, c in zip(history, tail[2:], strict=True):
                require(
                    c.case == f"history-{r['trial']}-{r['order']}-{r['index']}"
                    and c.seconds <= r["checks_s"] + 0.00001
                    and (previous is None or c.start >= previous - 0.001),
                    (name, c.case),
                )
                previous = c.start + c.seconds + r["wall_s"]
            checks = checks[: len(all_rows)]
        if name == "turns" and (p.parent / "partial-dialogue.jsonl").is_file():
            completed = list(
                map(
                    json.loads,
                    (p.parent / "partial-dialogue.jsonl").read_text().splitlines(),
                )
            )
            n = len(all_rows)
            require(
                len(checks) == n + len(completed) + 1
                and checks[-1].case == "code-2-retain",
                "interrupted three-turn run",
            )
            yield measure(
                name, "partial-dialogue", "all", completed, checks[n:-1], total, require
            )
            checks = checks[:n]
        yield measure(name, "all", "all", all_rows, checks, total, require)
        cursor = 0
        for suite in suite_names:
            items = groups[arm, suite]

            def condition(row, worker=name):
                if worker == "roots":
                    return "priority" if row["keep"] else "usual"
                return row.get("policy", "all")

            for policy, records in itertools.groupby(items, key=condition):
                rows = list(records)
                end = cursor + len(rows)
                yield measure(
                    name, suite, policy, rows, checks[cursor:end], total, require
                )
                cursor = end
        require(cursor == len(checks), p)
