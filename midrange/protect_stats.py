"""Check file checkpoint state, command timing and text for both priorities."""

import json
from hashlib import sha256
from pathlib import Path

import begin_cases
import protect_trial as trial
import source_trials
import target
from report import require

HERE = Path(__file__).resolve().parent


def read(folder, repeat):
    prefix = "repeat-" if repeat else ""

    def lines(name):
        return (folder / (prefix + name)).read_text().splitlines()

    files = source_trials.collect()
    docs = {
        size: sha256(source_trials.archive(size, files).encode()).hexdigest()
        for size in trial.SIZES
    }
    cases = begin_cases.cases()
    extra = {
        name: digest
        for digest, name in [
            s.split() for s in (folder / "extra.check").read_text().splitlines()
        ]
    }
    require(
        extra
        == {
            "samples/fresh.json": sha256(
                (json.dumps(cases, indent=2) + "\n").encode()
            ).hexdigest(),
            "../probe/protect_trial.py": sha256(
                (HERE / "protect_trial.py").read_bytes()
            ).hexdigest(),
        },
        "priority tasks",
    )
    states = lines("states.check")
    plan = list(trial.tasks(cases, repeat))
    require(
        len(plan) == len(states) == (52 if repeat else 156), "priority request count"
    )
    previous = 0
    epoch = None
    for entry, line, state, route, fallback in zip(
        plan,
        lines("client.jsonl"),
        states,
        lines("routes.check"),
        lines("fallback.check"),
        strict=True,
    ):
        size, order, flag, slot, phase, case = entry
        row = json.loads(line)
        switch, n, point, hit, mask, pages, intact, moved = map(int, state.split())
        width, proposed = map(int, route.split())
        lookup, neural = map(int, fallback.split())
        label = (size, flag, slot, phase, case["id"])
        if epoch is None:
            epoch = row["epoch"]
        require(
            row["epoch"] == epoch
            and (row["size"], row["enabled"], row["slot"], row["phase"], row["case"])
            == label
            and row["group"] == trial.tag(size, flag, slot, repeat)
            and row["order"] == order
            and row["instruction"] == case["instruction"]
            and row["source_sha256"] == sha256(case["source"].encode()).hexdigest()
            and row["project_sha256"] == docs[size]
            and row["finish"] in ("stop", "length")
            and 0 < row["output"] <= 768
            and (switch, n, hit) == (flag, row["input"], row["reused"])
            and abs(n - size) < 2048
            and point % 64 == 0
            and n - 2048 < point < n
            and 0 <= hit < n
            and (phase != "open" or hit == 0)
            and pages == (point - 1) // 576
            and 0 <= intact <= pages
            and mask in range(4)
            and 0 <= moved <= 4
            and (not moved or (flag and mask == 3 and hit >= point and intact == pages))
            and width == 7
            and proposed == lookup
            and lookup > 0
            and neural >= 0
            and (not neural or lookup >= 12)
            and 0
            < row["first_token_ms"]
            <= row["first_text_ms"]
            <= row["client_s"] * 1000 + 1
            and row["client_s"] <= row["command_s"] + 0.001
            and 0 <= row["checks_s"] < 600
            and -0.00001
            <= row["elapsed_s"] - previous - row["checks_s"] - row["command_s"]
            <= 0.5,
            label,
        )
        previous = row["elapsed_s"]
        exact = (
            row["finish"] == "stop" and target.unfence(row["reply"]) == case["expected"]
        )
        yield {
            **row,
            "point": point,
            "mask": mask,
            "pages": pages,
            "intact": intact,
            "moved": moved,
            "correct": int(exact),
        }


def pairs(rows, repeat):
    for a, b in zip(
        *[[r for r in rows if r["enabled"] == v] for v in (0, 1)], strict=True
    ):
        require(
            all(
                a[k] == b[k]
                for k in (
                    "size",
                    "case",
                    "slot",
                    "phase",
                    "input",
                    "point",
                    "instruction",
                    "project_sha256",
                    "source_sha256",
                )
            )
            and a["order"] != b["order"]
            and a["group"] != b["group"],
            (a["case"], b["case"]),
        )
        yield {
            "repeat": int(repeat),
            "size": a["size"],
            "slot": a["slot"],
            "case": a["case"],
            "phase": a["phase"],
            "input": a["input"],
            "point": a["point"],
            "pages": a["pages"],
            "protected_first": a["order"],
            "identical": int((a["finish"], a["reply"]) == (b["finish"], b["reply"])),
            **{
                method + "_" + k: r[k]
                for method, r in (("usual", a), ("protect", b))
                for k in (
                    "mask",
                    "intact",
                    "moved",
                    "reused",
                    "correct",
                    "output",
                    "first_text_ms",
                    "command_s",
                    "checks_s",
                )
            },
        }


def summary(paired):
    for size in trial.SIZES:
        allrows = [x for x in paired if x["size"] == size]
        if not allrows:
            continue
        items = [r for r in allrows if r["phase"] != "open"]
        require(len(allrows) == 26 and len(items) == 24, size)
        for mode in ("usual", "protect"):

            def field(r, k, mode=mode):
                return r[mode + "_" + k]

            yield {
                "repeat": items[0]["repeat"],
                "size": size,
                "mode": mode,
                "requests": len(items),
                "zero_reuse": sum(field(r, "reused") == 0 for r in items),
                "below_file": sum(field(r, "reused") < r["point"] for r in items),
                "missing_state": sum(not (field(r, "mask") & 2) for r in items),
                "missing_tail": sum(not (field(r, "mask") & 1) for r in items),
                "missing_pages": sum(field(r, "intact") < r["pages"] for r in items),
                "promoted": sum(field(r, "moved") > 0 for r in items),
                "tokens_computed": sum(r["input"] - field(r, "reused") for r in items),
                "correct": sum(field(r, "correct") for r in items),
                "identical": sum(r["identical"] for r in items),
                "commands_s": round(sum(field(r, "command_s") for r in items), 5),
                "with_loads_s": round(sum(field(r, "command_s") for r in allrows), 5),
                "with_checks_s": round(
                    sum(field(r, "command_s") + field(r, "checks_s") for r in allrows),
                    5,
                ),
            }


def tables(data, out, csv_file):
    allpairs, stats = [], []
    for repeat in (False, True):
        folder = data / "protect"
        if (folder / ("repeat-client.jsonl" if repeat else "client.jsonl")).is_file():
            block = list(pairs(list(read(folder, repeat)), repeat))
            allpairs.extend(block)
            stats.extend(summary(block))
    if stats:
        csv_file(out / "file_priority.csv", stats)
        csv_file(out / "file_pairs.csv", allpairs)
