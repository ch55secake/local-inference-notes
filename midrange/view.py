"""Build a stand-alone file-edit explorer from the original request timings."""

import argparse
import difflib
import json
from pathlib import Path

import begin_cases
import begin_stats
import board
import client_trials
import copy_stats
import dialogue_trial
import edit_cases
import edit_stats
import elapsed
import frame_stats
import input_stats
import name_stats
import offset_stats
import offset_trial
import pair_stats
import root_stats
import shift_stats
import span_stats
import target
import turn_stats
from client_profiles import CLIENTS
from results import (
    DATA,
    SIZES,
    WRITING,
    alone,
    boundary_pairs,
    by_size,
    client_calls,
    confirm,
    edit_summary,
    emitted,
    endings,
    first,
    load,
    matched,
    output_pairs,
    output_summary,
    practice_summary,
    require,
    select,
    source_trials,
    streaming,
    switch_summary,
    total,
    unfenced,
    validate,
    writing_rates,
)

HERE = Path(__file__).resolve().parent


def pair(a, b, stem):
    left, right = [validate(load(DATA / arm, stem), stem) for arm in (a, b)]
    matched(left, right)
    return left, right


def snapshot(rows, size):
    group = by_size(rows, size)
    change = alone(group, "edit")
    return {
        "new": first(alone(group, "willow")),
        "ask": (first(alone(group, "amber")) + first(alone(group, "harbour"))) / 2,
        "edit": first(change),
        "restore": first(alone(group, "restore")),
        "used": change["input_tokens"],
        "reused": change["reused"],
        "write": streaming(select(group, *WRITING)),
        "copy": streaming(select(group, "copy0", "copy1")),
        "exact": sum(r["correct"] is True for r in group),
    }


def files(arms, n):
    rows = [by_size(arm, n) for arm in arms]
    return {
        "files": len(source_trials.FILES[str(n)]),
        "rows": [
            {
                "input": x["input_tokens"],
                "prefix": x["prefix"],
                "old": first(x),
                "new": first(y),
                "reuse": y["reused"],
                "pass": x["correct"] and y["correct"],
                "label": x["kind"].capitalize(),
                "phase": x["phase"].capitalize(),
            }
            for x, y in zip(*rows, strict=True)
        ],
    }


def sequences(worker, stem, rows, launch=None):
    if launch is None:
        launch = worker
    log = DATA / launch / "gaps.txt"
    if not log.is_file():
        return []
    checks = elapsed.read_checks(log, require)
    summaries = []
    for i, estimate in enumerate(
        board.summary(DATA, {(worker, stem): rows}, total, require)
    ):
        segment = slice(i * 9, i * 9 + 9)
        policy = estimate["policy"]
        trace = elapsed.measure(
            launch, stem, policy, rows[segment], checks[segment], total, require
        )
        require(trace["elapsed_s"] == estimate["elapsed_s"], policy)
        summaries.append({**estimate, **trace, "block": stem})
    require(len(summaries) * 9 == len(rows), stem)
    return summaries


def switching(candidate):
    arms = {
        "reference": "Original",
        "aligned": "Tuned",
        candidate: "Focus",
        CLIENTS["focus8"]: "Focus8",
    }
    extra = {
        "history": "Partial",
        "resident": "Two files",
        "trio": "Four drafts",
        "replay": "Replay",
    }
    arms.update(
        {
            name: label
            for name, label in extra.items()
            if (DATA / name / "rotation.trace").exists()
        }
    )
    runs = [validate(load(DATA / arm, "rotation"), "rotation") for arm in arms]
    for rows in runs[1:]:
        matched(runs[0], rows)
    probes, energy = [], []
    if (DATA / "trio" / "switches.trace").exists():
        logs = validate(load(DATA / "trio", "switches"), "switches")
        probes = list(switch_summary(logs))
        energy = list(board.summary(DATA, {("trio", "switches"): logs}, total, require))
    projects, wall = [], {}
    if (DATA / "anchors" / "projects.trace").exists():
        order = validate(load(DATA / "anchors", "projects"), "projects")
        projects = list(switch_summary(order))
        wall = {
            sample["policy"]: sample
            for sample in sequences("anchors", "projects", order, "anchors-reverse")
        }
    shifts, times, during, live = [], [], [], []
    for worker, suite, n, policies, table, watch in (
        ("spread", "shift", 3, shift_stats.POLICIES, shifts, times),
        ("during", "keep", 2, shift_stats.DURING_POLICIES, during, live),
    ):
        for i in range(n):
            profile, stem = f"{worker}{i}", f"{suite}{i}"
            folder = DATA / profile
            if (folder / (stem + ".trace")).exists():
                batch = validate(load(folder, stem), stem)
                table.extend(
                    shift_stats.compare(batch, matched, first, total, policies)
                )
                watch.extend(sequences(profile, stem, batch))
    return {
        "shifts": shifts,
        "times": times,
        "during": during,
        "live": live,
        "client": list(client_trials.observations(DATA, require)),
        "projects": projects,
        "wall": wall,
        "control": probes,
        "board": energy,
        "names": list(arms.values()),
        "visits": [
            {
                "doc": visit[0]["document"],
                "size": visit[0]["size"],
                "time": [first(row) for row in visit],
                "hits": [row["reused"] for row in visit],
            }
            for visit in zip(*runs, strict=True)
        ],
        "total": [total(rows) for rows in runs],
        "correct": [sum(bool(r["correct"]) for r in rows) for rows in runs],
    }


def output_tests(candidate):
    groups = {
        (candidate, stem): validate(load(DATA / candidate, stem), stem)
        for stem in ("examples", "transfer")
    }
    rows = list(output_summary(list(output_pairs(groups))))
    return {
        f"{group}_{size}": [
            r for r in rows if r["suite"] == group and r["size"] == size
        ]
        for group in ("examples", "transfer")
        for size in (32768, 65536, "pooled")
    }


def followups(candidate):
    runs = {(candidate, "inputs"): validate(load(DATA / candidate, "inputs"), "inputs")}
    counts = {
        x["size"]: x["input_tokens"]
        for x in runs[candidate, "inputs"]
        if x["kind"] == "load"
    }
    return {
        f"{s['size']}_{s['task']}": {**s, "initial": counts[s["size"]]}
        for s in input_stats.compare(runs, first, total)
        if s["size"] in SIZES
    }


def combined():
    rows = {
        (arm, "inputs"): validate(load(DATA / arm, "inputs"), "inputs")
        for arm in ("memo", "followup")
    }
    factors = list(input_stats.factors(rows, first, total))
    return {str(n): [s for s in factors if s["size"] == n] for n in SIZES}


def copies():
    groups = {}
    for old, new, _ in copy_stats.ARMS:
        for path in sorted((DATA / new).glob("*.trace")):
            for name in [old, new]:
                groups[name, path.stem] = load(DATA / name, path.stem)
    pairs = list(copy_stats.observations(groups, matched, first))
    return {
        str(n): list(
            copy_stats.summary([p for p in pairs if abs(p["input"] - n) <= 2048])
        )
        for n in SIZES
    }


def checkpoints():
    table = {}
    for label, arm, page in [("BF16", "edge", 576), ("INT8", "edge8", 1152)]:
        if not (DATA / arm / "endings.trace").exists():
            continue
        raw = validate(load(DATA / arm, "endings"), "endings")
        rows = list(endings(raw, page))
        table[label] = {
            str(n): [
                {r["mode"]: r for r in rows if r["file"] == num and r["band"] == n}
                for num in sorted({r["file"] for r in rows if r["band"] == n})
            ]
            for n in SIZES
        }
    return table


def precision():
    groups = {
        (arm, stem): validate(load(DATA / arm, stem), stem)
        for arm in (
            "reference",
            "followup",
            "int8",
            "copies",
            "copies8",
            "edge",
            "edge8",
        )
        for stem in ("confirm", "practice")
        if (DATA / arm / f"{stem}.trace").is_file()
    }
    arms = ("reference", *CLIENTS.values())
    rows = [r for r in writing_rates(groups) if r["profile"] in arms]
    tasks = sorted(
        (r for r in practice_summary(groups) if r["profile"] in arms),
        key=lambda s: arms.index(s["profile"]),
    )
    return {
        str(n): {
            "writing": [x for x in rows if x["input"] == size],
            "code": [x for x in tasks if x["size"] == n],
        }
        for n, size in zip(SIZES, confirm.SIZES, strict=True)
    }


def patch_lines(before, after):
    """Keep small hunks of supplied Python as text. Never interpret the reply."""
    lines = list(
        difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2)
    )
    return "\n".join(lines[2:])


def paired_terminals():
    records = []
    for stem in pair_stats.NAMES:
        matches, totals = pair_stats.replay(DATA, stem)
        if not matches:
            continue
        for i, label in (
            [(0, "49K then 65K · 896"), (1, "65K then 49K · 896")]
            if stem == "pair"
            else [
                (
                    "all",
                    {
                        "long": "49K and 65K · 1,536",
                        "large": "Two 65K files · 1,536",
                        "repeat": "Two new 65K files · 1,536",
                    }[stem],
                )
            ]
        ):
            rows = [r for r in matches if i == "all" or r["block"] == i]
            writers = [r for r in rows if r["kind"] == "write"]
            records.append(
                {
                    "label": label,
                    "limit": 896 if stem == "pair" else 1536,
                    "twoLarge": stem == "large",
                    "repeat": stem == "repeat",
                    "changes": [
                        [
                            r["file"],
                            r["step"],
                            r["usual_reused"],
                            r["priority_reused"],
                            r["usual_first_text_ms"],
                            r["priority_first_text_ms"],
                            r["same_reply"],
                        ]
                        for r in writers
                        if r["usual_reused"] != r["priority_reused"]
                    ],
                    "length": len(writers),
                    "same": sum(r["same_reply"] for r in writers),
                    "results": [r for r in totals if r["block"] == i],
                }
            )
    return records


def file_priority():
    directory = DATA / "roots"
    choices = []
    for stem in root_stats.FILES:
        if not (directory / (stem + ".trace")).is_file():
            continue
        rows = validate(load(directory, stem), stem)
        cases = list(
            root_stats.pairs(
                stem, list(root_stats.read(directory, stem, rows)), first, total
            )
        )
        choices.append(
            {
                "size": cases[0]["size"],
                "trials": [x for x in cases if x["kind"] == "write"],
                "costs": list(root_stats.summary(cases)),
            }
        )
    return choices


def dialogue():
    if not (DATA / "dialogue/dialogue.trace").is_file():
        return []
    rows = validate(load(DATA / "dialogue", "dialogue"), "dialogue")
    examples = []
    for i, task in enumerate(dialogue_trial.TASKS):
        context = {"task": task}
        for method in ("normal", "retain"):
            code, name, argument = [
                r
                for r in rows
                if r["kind"] != "load" and r["task"] == i and r["mode"] == method
            ]
            context[method] = {
                "code": code["reply"],
                "retrievals": [
                    {
                        "answer": r["reply"].strip(),
                        "expected": r["expected"],
                        "correct": r["correct"],
                        "first": first(r),
                        "reused": r["reused"],
                    }
                    for r in (name, argument)
                ],
            }
        examples.append(context)
    return examples


def chat():
    if not (DATA / "turns/turns.trace").is_file():
        return {}
    records = validate(load(DATA / "turns", "turns"), "turns")
    pairs = list(turn_stats.pairs(records, first, total))
    return {
        str(s["size"]): {
            "score": s,
            "cases": [p for p in pairs if p["size"] == s["size"]],
        }
        for s in turn_stats.summary(pairs)
        if s["size"] != "all"
    }


def partial_tokens():
    if not (DATA / "name-fresh/split.jsonl").is_file():
        return []
    pieces = {r["case"]: r for r in name_stats.read(DATA)}
    split = {r["case"]: r for r in name_stats.diagnostics(DATA, "split")}
    return [
        {"source": pieces[r["case"]], "choice": r, "split": split[r["case"]]}
        for r in name_stats.diagnostics(DATA, "choice")
    ]


def openings():
    records = {}
    for panel in ("fast", "name", "fresh", "pilot"):
        folder = DATA / begin_stats.dirname(panel)
        if not (folder / "client.jsonl").is_file():
            continue
        tasks = begin_cases.cases() if panel != "pilot" else list(edit_cases.cases())
        specs = {c["id"]: c for c in tasks}
        commands = list(edit_stats.read(folder, panel=panel))
        results = list(begin_stats.read(DATA, panel))
        scores = list(begin_stats.summary(panel, results))[-1]
        cards = []
        for p, a, b in zip(results, commands[::2], commands[1::2], strict=True):
            if p["function"] == "load":
                continue
            task = specs[p["function"]]
            card = {
                "size": p["size"],
                "name": p["function"],
                "request": task["instruction"],
                "expected": patch_lines(task["source"], task["expected"]),
                "added": p["begun_input"] - p["free_input"],
            }
            for r in (a, b):
                card[r["mode"]] = {
                    "exact": r["correct"],
                    "same_tree": frame_stats.score(r, task["expected"])[1],
                    "change": begin_stats.footprint(
                        task["source"], target.unfence(r["reply"])
                    )
                    if r["accepted"]
                    else "reject",
                    "accepted": r["accepted"],
                    "finish": r["finish"],
                    "time": r["command_s"],
                    "length": r["output"],
                    "diff": patch_lines(task["expected"], target.unfence(r["reply"])),
                }
            cards.append(card)
        records[panel] = {"scripts": cards, "score": scores}
    return records


def draft_changes(pairs, responses, tasks=None):
    """Keep actual line changes visible, including errors in matching replies."""
    by_id = {
        (r["size"], r["case" if tasks else "kind"], r["mode"]): r
        for r in responses
        if (r["case"] != "load" if tasks else r["phase"] == "edit")
    }
    require(len(by_id) == 2 * len(pairs), "missing edit response")
    for pair in pairs:
        key = pair["function"]
        if tasks:
            request = tasks[key]
            pair["instruction"] = request["instruction"]
            pair["requested"] = patch_lines(request["source"], request["expected"])
        for mode in ("neural", "source"):
            r = by_id[pair["size"], key, mode]
            expected = tasks[key]["expected"] if tasks else r["expected"]
            reply = target.unfence(r["reply"])
            exact = reply == expected and r["finish"] == "stop"
            require(exact == bool(pair[mode + "_correct"]), key)
            pair[mode + "_diff"] = patch_lines(expected, reply)
            pair[mode + "_finish"] = r["finish"]


def drafts():
    tests = {}
    for arm in (
        "span",
        "backoff",
        "hint7",
        "span13",
        "steady13",
        "span8",
        "backoff8",
        "byte13",
    ):
        fallback = span_stats.proposal_width(arm) > 6
        suite = "fallback" if fallback else "proposals"
        if not (DATA / arm / (suite + ".trace")).is_file():
            continue
        rows = validate(load(DATA / arm, suite), suite)
        span_stats.receipts(DATA / arm / "routes.check", rows)
        pairs = list(span_stats.compare(arm, rows, first, total, unfenced, emitted))
        if fallback:
            marks = [
                m
                for m in span_stats.switches(arm, DATA / arm, rows)
                if m["stage"] == "edit"
            ]
            for m, p in zip(marks, pairs, strict=True):
                require(m["case"].endswith("-" + p["function"]), m["case"])
                p["fallback_calls"] = m["neural_calls"]
        draft_changes(pairs, rows)
        tests[arm] = pairs
    tasks = {t["id"]: t for t in edit_cases.cases()}
    for name, width in (("focus-edit", None), *edit_stats.FAST):
        folder = DATA / name
        if not (folder / "client.jsonl").is_file():
            continue
        records = (
            edit_stats.fast_read(folder, width) if width else edit_stats.read(folder)
        )
        records = list(records)
        items = list(edit_stats.compare(records))
        label = "terminal" + str(width or "")
        for p in items:
            for mode in ("neural", "source"):
                p[mode + "_total_ms"] = 1000 * p.pop(mode + "_command_s")
                p[mode + "_tokens"] = p.pop(mode + "_output")
                p[mode + "_first_ms"] = p.pop(mode + "_first_text_ms")
        tests[label] = [p for p in items if p["function"] != "load"]
        draft_changes(tests[label], records, tasks)
    return tests


def offsets():
    groups = {
        (arm, "offsets"): validate(load(DATA / arm, "offsets"), "offsets")
        for arm in offset_trial.PROFILES
        if (DATA / arm / "offsets.trace").is_file()
    }
    if len(groups) != len(offset_trial.PROFILES):
        return {}
    tables = list(offset_stats.summary(groups, matched, first, total, require))
    return {
        str(n): {
            "table": [r for r in tables if r["band"] == n],
            "points": [
                {
                    "n": a["input_tokens"],
                    "edit": a["revision"],
                    "label": a["label"],
                    "kind": a["kind"],
                    "results": [
                        [
                            unit,
                            r["input_tokens"] - r["reused"],
                            round(first(r), 2),
                            round(total([r]) * 1000, 2),
                            r["correct"],
                        ]
                        for unit, r in ((64, a), (32, b), (16, c))
                    ],
                }
                for a, b, c in zip(
                    *(
                        groups[name, "offsets"]
                        for name in ("offset64", "offset32", "offset16")
                    ),
                    strict=True,
                )
                if a["size"] == n and a["revision"]
            ],
        }
        for n in SIZES
    }


def terminal():
    if not all((DATA / name / "client.txt").is_file() for name in CLIENTS):
        return {}
    originals = load(DATA / "aligned", "main")
    return {
        name: list(client_calls(DATA / name / "client.txt", name, originals))
        for name in CLIENTS
    }


def data(candidate=CLIENTS["focus"]):
    main = pair("reference", candidate, "main")
    full, tuned = pair("seven", "aligned", "edits")
    src = pair("reference", candidate, "source")
    code = {
        ("aligned", stem): validate(load(DATA / "aligned", stem), stem)
        for stem in ("patches", "pilot", "follow", "second")
    }
    messages = list(edit_summary(list(boundary_pairs(code))))
    changes = [
        {
            "line": x["permille"] / 10,
            "start": x["prefix"],
            "old": first(x),
            "new": first(y),
            "reuse": y["reused"],
            "available": x["input_tokens"],
            "pass": x["correct"] and y["correct"],
        }
        for x, y in zip(full[1:], tuned[1:], strict=True)
    ]
    return {
        "cases": {str(n): [snapshot(rows, n) for rows in main] for n in SIZES},
        "files": {str(n): files(src, n) for n in SIZES},
        "changes": changes,
        "messages": messages,
        "switching": switching(candidate),
        "outputs": output_tests("recent"),
        "followups": followups(candidate),
        "combined": combined(),
        "copies": copies(),
        "endings": checkpoints(),
        "offsets": offsets(),
        "drafts": drafts(),
        "openings": openings(),
        "nameCache": list(name_stats.cache_pairs(DATA))
        if (DATA / "name-cache/client.jsonl").is_file()
        else [],
        "pieces": partial_tokens(),
        "frames": list(frame_stats.summary(DATA)),
        "chat": chat(),
        "dialogue": dialogue(),
        "priority": file_priority(),
        "fileClients": paired_terminals(),
        "editSessions": list(edit_stats.session_pairs(edit_stats.session_rows(DATA))),
        "precision": precision(),
        "terminal": terminal(),
        "timeline": [total(rows[1:]) for rows in (full, tuned)],
    }


def render(out):
    template = (HERE / "view.template").read_text()
    assert template.count("{{data}}") == 1
    # Embedded code and raw differences can contain end tags.
    dataset = json.dumps(data(), separators=(",", ":")).replace("<", r"\u003c")
    out.write_text(template.replace("{{data}}", dataset))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=HERE / "explorer.html")
    render(args.parse_args().out)
