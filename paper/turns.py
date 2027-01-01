"""Rebuild the tables in the two-conversation study from terminal receipts."""

import argparse
from pathlib import Path
from statistics import median

from revisions import HERE, r, table

LIVE = {
    "room88": "Original, 0.88",
    "roomstep": "Final refresh, 0.88",
    "room90": "Original, 0.90",
    "follow90": "Longer interval",
    "turn90": "Recent prompt",
    "prior90": "Before marker",
}
FIXED = {
    "fixedbase": "Original, 0.90",
    "fixedfile": "Longer interval",
    "fixedturn": "Recent prompt",
}


def trials(names):
    for key, title in names.items():
        folder = r.DATA / key / "growing"
        if (folder / "commands.jsonl").is_file():
            yield key, (title, list(r.growing_stats.commands(folder)))


def return_times(runs):
    for title, rows in runs.values():
        visits = rows[2:]
        waits = [x["first_ms"] for x in visits]
        yield (
            title,
            sum(not x["reused"] for x in visits),
            f"{median(waits):,.1f}",
            f"{max(waits):,}",
            f"{sum(waits) / 1000:.3f}",
            f"{sum(x['client_s'] for x in visits):.2f}",
            f"{sum(x['output'] for x in visits):,}",
        )


def wall_times(runs):
    for title, rows in runs.values():
        opens = sum(x["client_s"] for x in rows[:2])
        elapsed = sum(x["client_s"] for x in rows)
        checks = sum(x["checks_s"] for x in rows)
        yield (
            title,
            f"{opens:.2f}",
            f"{elapsed:.2f}",
            f"{checks:.2f}",
            f"{sum(x['turn_s'] for x in rows) + checks:.2f}",
            sum(x["finish"] == "length" for x in rows),
            sum(x["correct"] or 0 for x in rows),
        )


def agreement(runs):
    for a, b, label in (
        ("room88", "roomstep", "Final refresh"),
        ("room88", "room90", "Larger pool"),
        ("room90", "follow90", "Longer interval"),
        ("follow90", "turn90", "Recent prompt"),
        ("turn90", "prior90", "Before marker"),
    ):
        if a not in runs or b not in runs:
            continue
        pairs = list(r.growing_stats.pairs(runs[a][1], runs[b][1]))
        keep = [row for row in pairs if row["same_history"]]
        yield (
            label,
            len(keep),
            sum(row["same_reply"] for row in pairs),
            sum(
                row["same_reply"] and row["base_output"] == row["more_output"]
                for row in keep
            ),
            *(
                f"{sum(row[k + '_first_ms'] for row in keep) / 1000:.3f}"
                for k in ("base", "more")
            ),
        )


def boundaries(runs):
    for name in ("room90", "follow90", "turn90", "prior90"):
        if name not in runs:
            continue
        title, rows = runs[name]
        for i in (29, 33):
            item = rows[i - 1]
            yield (
                title,
                i,
                f"{item['input']:,}",
                f"{item['reused']:,}",
                f"{item['first_ms']:,}",
                f"{item['client_s']:.2f}",
            )


def alignments():
    for name, policy in (("alignend", "Recent prompt"), ("alignsafe", "Before marker")):
        inputs = r.alignment_stats.inspect(r.DATA / name / "alignment")
        for row in r.alignment_stats.summary(name, *inputs):
            if row["sample"] not in ("offset_1_to_3", "other_offsets"):
                continue
            yield (
                policy,
                "1--3" if row["sample"] == "offset_1_to_3" else "Other",
                row["turns"],
                row["selected_past_match"],
                row["reloads"],
                f"{row['median_ms']:,.1f}",
                f"{row['max_ms']:,}",
                f"{row['client_s']:.2f}",
            )


def keyed():
    settings = (
        ("alignend", "Recent prompt"),
        ("alignsafe", "Before marker"),
        ("alignkey", "Include lookahead"),
        ("alignwrite", "Also request state"),
    )
    for name, label in settings:
        folder = r.DATA / name / "alignment"
        if not (folder / "tokens.jsonl").exists():
            continue
        _, visits = r.alignment_stats.inspect(folder)
        by_case = {x["region"]: x for x in r.alignment_stats.key_offsets(name, visits)}
        total = by_case["all"]
        yield (
            label,
            total["ineligible_keys"],
            total["no_new_state"],
            *(by_case[k]["reloads"] for k in ("inside", "equal", "earlier")),
            f"{total['max_ms']:,}",
            f"{total['client_s']:.2f}",
        )


def switching():
    workers = (
        ("return90", "Original, 0.90"),
        ("return91", "Two heads, 0.91"),
        ("turn91", "Also write, 0.91"),
    )
    reference = list(r.growing_stats.commands(r.DATA / "prior90/growing"))
    caps = {row["profile"]: row for row in r.gpu_stats.capacities()}
    for name, label in workers:
        folder = r.DATA / name / "returning"
        if not (folder / "tokens.jsonl").exists():
            continue
        rows = list(r.growing_stats.commands(folder))
        groups = {
            row["sample"]: row
            for row in r.growing_stats.returning_summary(name, rows, reference)
        }
        first = groups["repeated_returns"]
        tail = groups["extra_switches"]
        yield (
            label,
            f"{caps[name]['peak_mib']:,}",
            f"{caps[name]['tokens']:,}",
            f"{first['client_s']:.2f}",
            tail["reloads"],
            f"{tail['max_ms']:,}",
            f"{tail['client_s']:.2f}",
            f"{groups['all']['correct']}/{groups['all']['graded']}",
        )


def make():
    runs = dict(trials(LIVE))
    pinned = dict(trials(FIXED))
    output = "% Generated by paper/turns.py from the two-terminal study.\n"
    for name, generator in (
        ("ChatReturnTimes", return_times),
        ("ChatFullTimes", wall_times),
        ("ChatAgreement", agreement),
        ("ChatLateTurns", boundaries),
    ):
        output += table(name, generator(runs))
    if len(pinned) == len(FIXED):
        for _, rows in pinned.values():
            list(r.growing_stats.fixed_summary(runs["room90"][1], rows))
        output += table("PinnedReturns", return_times(pinned))
        output += table("PinnedFull", wall_times(pinned))
    if all(
        (r.DATA / name / "alignment/tokens.jsonl").is_file()
        for name in ("alignend", "alignsafe")
    ):
        output += table("ChatAlignments", alignments())
        if (r.DATA / "alignkey/alignment/tokens.jsonl").is_file():
            output += table("KeyedReturns", keyed())
    if (r.DATA / "return91/returning/tokens.jsonl").is_file():
        output += table("MoreSwitches", switching())
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "turns.tex")
    p.parse_args().out.write_text(make())
