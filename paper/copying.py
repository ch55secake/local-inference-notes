"""Recompute tables for the source-proposal paper from the audited CSVs."""

import argparse
from pathlib import Path

from clients import rows, table

HERE = Path(__file__).resolve().parent
LOOKUP = "lookup"
C = "english@4"
M = "english+input@8"
N = "native@8"
W = "weighted@8"


def macro(name, data):
    return "\\newcommand{\\" + name + "}{%\n" + rows(data) + "}\n"


def number(r, key, digits=1):
    return f"{float(r[key]):,.{digits}f}"


def index(name, group="unseen"):
    return {r["setting"]: r for r in table(LOOKUP, name) if r["group"] == group}


def pairs(name, group="unseen"):
    return {
        (r["control"], r["test"]): r for r in table(LOOKUP, name) if r["group"] == group
    }


def comparison(r):
    return [
        f"{int(r['sooner'])}/{int(r['pairs'])}",
        f"{int(r['same_ids'])}/{int(r['pairs'])}",
        number(r, "time_saved_pct").replace("-", r"\textminus{}"),
        "["
        + number(r, "save_lo").replace("-", r"\textminus{}")
        + ", "
        + number(r, "save_hi").replace("-", r"\textminus{}")
        + "]",
    ]


def summary(data, prompt, name, n=48):
    r = data[prompt]
    assert int(r["requests"]) == n
    return [
        name,
        number(r, "seconds", 2),
        number(r, "tps"),
        number(r, "stream_tps"),
        number(r, "median_first_ms"),
        f"{int(r['exact'])}/{n}",
    ]


def roundrow(data, key, name):
    d = data[key]
    return [
        name,
        number(d, "draft_steps", 0),
        number(d, "tokens_after_first_per_step", 2),
        number(d, "median_step_ms", 2),
        number(d, "p95_step_ms", 2),
        number(d, "max_gap_ms", 1),
    ]


def projection():
    data = index("head_summary")
    targets = table(LOOKUP, "head_targets")
    batch = []
    for setting in data:
        proposer, length = setting.split("@")
        label = "Single" if length == "0" else f"{proposer.capitalize()} {length}"
        matches = [
            r for r in targets if r["group"] == "unseen" and r["setting"] == setting
        ]
        assert len(matches) == 48
        same = sum(int(r["same_ids"]) for r in matches)
        batch.append([*summary(data, setting, label), f"{same}/48"])
    return macro("OriginalHead", batch)


def transfer():
    changes = []
    for group, label in [
        ("transfer", "Go and JS"),
        ("unseen", "New Python"),
        ("new-edits", "First study"),
    ]:
        data = index("wide_summary", group)
        comparisons = pairs("wide_paired", group)
        for a, b in comparisons:
            if a.split("@")[0] != b.split("@")[0]:
                continue
            changes.append(
                [
                    label,
                    a.split("@")[0].capitalize(),
                    number(data[a], "seconds", 2),
                    number(data[b], "seconds", 2),
                    *comparison(comparisons[a, b]),
                ]
            )
    assert len(changes) == 6
    return macro("LongerBlocks", changes)


def render():
    names = {C: "Neural 4", M: "Adapted 8", N: "Native 8", W: "Weighted 8"}
    batch = index("summary")
    p = pairs("paired")
    assert set(batch) == set(names)
    assert all(
        r["stopped"] == "48" and r["tokens"] == "13354" and r["exact"] == "34"
        for r in batch.values()
    )
    assert all(r["same_ids"] == "48" and r["regressions"] == "0" for r in p.values())
    out = macro("SprintTimes", [summary(batch, k, label) for k, label in names.items()])
    out += macro(
        "SprintRounds", [roundrow(batch, k, label) for k, label in names.items()]
    )
    out += macro(
        "SprintContrasts",
        [
            [names[a], names[b], *comparison(p[a, b])]
            for a, b in [(M, W), (M, N), (N, W), (C, W)]
        ],
    )
    panels = []
    for group, label in [
        ("new-edits", "First study"),
        ("edits", "Earlier edits"),
        ("last", "Instruction last"),
    ]:
        r = pairs("paired", group)[M, W]
        panels.append([label, number(r, "a_s", 2), number(r, "b_s", 2), *comparison(r)])
    out += macro("EarlierPanels", panels)
    changes = []
    f = {
        r["subset"]: r
        for r in table(LOOKUP, "factors")
        if r["control"] == M and r["test"] == W
    }
    for k, caption in [
        ("literal", "Literal"),
        ("rename", "Rename"),
        ("insert", "Insert"),
        ("delete", "Delete"),
        ("all", "All edits"),
    ]:
        r = f[k]
        changes.append(
            [
                caption,
                number(r, "pairs", 0),
                *[
                    number(r, name, 3)
                    for name in (
                        "first_s",
                        "round_count_s",
                        "round_spacing_s",
                        "saved_s",
                    )
                ],
            ]
        )
    out += macro("TimingSplit", changes)
    out += projection()
    out += transfer()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "copying.tex")
    p.parse_args().out.write_text(render())
