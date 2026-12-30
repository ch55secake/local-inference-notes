"""Build a single offline HTML report from validated traces. Model text stays inert."""

import csv
import difflib
import itertools
import json
from pathlib import Path

from analyse import group_pairs, summarise, validate

HERE = Path(__file__).resolve().parent
LABELS = {
    "contrast": "Code & story prefixes",
    "fresh": "New code & stories",
    "updates": "New Python edits",
    "sweep": "Six earlier prompts",
    "five": "Cheese essays",
    "short": "Short essays",
    "final": "Everyday writing & code",
    "blind": "Earlier writing set",
    "hold": "New everyday prompts",
    "audit": "Exact answers",
    "edits": "Exact code edits",
    "patches": "Python function edits",
    "fiction": "Complete stories",
    "prime": "Warmup",
}


RUN_NAMES = {
    "contrast": "Code & story prefixes",
    "greedy": "Code & story prefixes",
    "fiction": "Complete stories",
    "patches": "Python edits · 2–4",
    "edits": "Small edits · first run",
    "editg": "Small edits · 2–4",
    "editsback": "Small edits · reverse order",
    "control": "Previous prompts · 2–4",
    "xdefault": "Default versus explicit 4",
    "xpatches": "Python edits · 4–8",
    "xback": "Python edits · 4–8 reversed",
    "xsmall": "Small edits · 4–8",
    "xgreedy": "Code & story prefixes · 4–8",
    "xstories": "Complete stories · automatic",
    "xnormal": "Everyday · automatic",
    "xconfirm": "New Python edits · 4 and 6",
    "xnew": "New Python edits · automatic",
    "xfresh": "New code & stories · automatic",
}


def compact(r):
    changes = []
    if r.get("correct") is False and isinstance(r["expected"], str):
        changes = list(
            difflib.unified_diff(
                r["expected"].splitlines(),
                r["reply"].strip().splitlines(),
                lineterm="",
                n=1,
            )
        )[2:]
    return {
        "answer": r["reply"],
        "changes": changes,
        "meanDraft": round(r["counts"]["draft_tokens"] / r["counts"]["drafts"], 2)
        if r["counts"]["drafts"]
        else None,
        "n": r["generated"],
        "ms": round(r["e2e_ms"], 2),
        "first": round(r["visible_ms"], 2),
        "peak": round(r["max_gap_ms"], 2),
        "done": r["finish"] == "stop",
        "right": r.get("correct"),
        "prefill": round(1000 * r["counts"]["request_prefill_time_seconds_sum"], 3),
        "token": round(r["first_token_ms"], 2),
    }


def dataset(name, rows):
    if len({(r["suite"], r["temperature"]) for r in rows}) != 1:
        raise ValueError("One suite and temperature per dataset")
    if any(x["end"] > y["start"] for x, y in itertools.pairwise(rows)):
        raise ValueError("Overlapping traces")
    first = rows[0]
    groups = group_pairs([validate(r) for r in rows])
    arms = sorted(groups[0], key=lambda k: (k != 4, -k))
    base = arms[0]
    label = RUN_NAMES.get(name, LABELS.get(first["suite"], first["suite"]))
    kind = "greedy" if first["temperature"] == 0 else f"T {first['temperature']}"
    cases = []
    for pair in groups:
        r = pair[base]
        cases.append(
            {
                "case": r["case"],
                "prompt": r["prompt"],
                "rep": r["rep"],
                "limit": r["limit"],
                "seed": r["seed"],
                "expected": r["expected"],
                "results": {str(k): compact(pair[k]) for k in arms},
            }
        )
    return {
        "name": name,
        "label": f"{label} · {kind}",
        "arms": arms,
        "cases": cases,
        "stats": [
            {k: round(v, 5) if type(v) is float else v for k, v in stat.items()}
            for stat in summarise(name, rows)
        ],
    }


def placement_views(rows):
    from position_report import by_order, by_width, comparison, split

    for name, blocks in split(rows).items():
        for fixed in (6, 4, "first", "last"):
            compare_order = isinstance(fixed, int)
            if not compare_order and name == "earlier":
                continue
            pairs = (
                by_order(blocks, fixed) if compare_order else by_width(blocks, fixed)
            )
            arms = ["first", "last"] if compare_order else [4, 6]
            what = f"{fixed} drafts" if compare_order else f"instruction {fixed}"
            cases = []
            for pair in pairs:
                r = pair[arms[0]]
                cases.append(
                    {
                        "case": r["case"],
                        "prompt": r["prompt"],
                        "other": pair["last"]["prompt"] if compare_order else None,
                        "rep": 0,
                        "limit": r["limit"],
                        "seed": r["seed"],
                        "expected": r["expected"],
                        "results": {str(k): compact(pair[k]) for k in arms},
                    }
                )
            yield {
                "name": f"order-{name}-{fixed}",
                "label": f"Edit order · {name} functions · {what}",
                "arms": arms,
                "cases": cases,
                "stats": [
                    {"group": "all", **comparison(pairs, arms[0], k)} for k in arms
                ],
            }


def render(datasets):
    if not datasets:
        raise ValueError("No validated datasets")
    template = (HERE / "reader.template").read_text()
    if template.count("%DATA%") != 1:
        raise ValueError("Missing or duplicate data slot")
    payload = json.dumps(
        datasets, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    timing = {}
    for key in ("lengths", "concurrent"):
        p = HERE / (key + ".csv")
        if p.is_file():
            with p.open() as f:
                timing[key] = list(csv.DictReader(f))
    aux = json.dumps(timing, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("%TIMES%", aux).replace("%DATA%", payload)


def main():
    paths = sorted(
        (HERE / "data").glob("*.jsonl"),
        key=lambda p: (
            p.stem != "xconfirm",
            p.stem != "xfresh",
            p.stem != "contrast",
            p.stem,
        ),
    )
    runs = [
        dataset(p.stem, list(map(json.loads, p.read_text().splitlines())))
        for p in paths
        if "prime" not in p.stem
    ]
    if (HERE / "data/position.trace").is_file():
        from placement import load

        views = list(placement_views(load()))
        runs[1:1] = sorted(views, key=lambda x: "earlier" in x["name"])
    (HERE / "compare.html").write_text(render(runs))
    print(
        f"Wrote {len(runs)} views with {sum(len(x['cases']) for x in runs)} groups of replies."
    )


if __name__ == "__main__":
    main()
