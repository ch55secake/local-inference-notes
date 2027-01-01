"""Audit the specific 64-token remainders exercised by the two new logs."""

from statistics import median

import alignment_trial as trial
import growing_stats as chat
from report import require


def inspect(folder):
    requests = list(chat.commands(folder))
    receipts = list(chat.token_boundaries(folder, requests))
    # Four initial requests open two logs and bring both into the test range.
    # Every subsequent request returns to one of the 16 selected alignments.
    transitions = []
    for step in receipts[2:]:
        i = step["turn"]
        past = requests[step["previous"] - 1]
        current = requests[i - 1]
        size = trial.target(past["log"], past["task"])
        require(
            i - step["previous"] == 2
            and current["log"] == past["log"]
            and 1 <= past["task"] <= 8
            and past["task"] + 1 == current["task"]
            and current["kind"] == "ticket",
            step,
        )
        transitions.append(
            {
                **step,
                "asked": size,
                "remainder": past["input"] % 64,
                "aligned_as_planned": int(size == past["input"]),
                "risk": int(0 < past["input"] % 64 < 4),
                "at_match": int(step["found"] == step["common"]),
                "key_limit": (step["common"] - 1) // 64 * 64,
                "key_overrun": int(
                    step["found"] > 0 and step["found"] + 1 > step["common"]
                ),
                "reload": int(not current["reused"]),
                "correct": current["correct"],
                "client_s": current["client_s"],
            }
        )
    require(len(transitions) == 16, folder)
    if folder.parent.name in ("alignkey", "alignwrite"):
        require(
            all(
                t["target"] == t["key_limit"]
                and not t["key_overrun"]
                and t["reused"] < t["common"]
                for t in transitions
            ),
            folder,
        )
    if (folder / "requested.check").is_file() or folder.parent.name == "alignwrite":
        by_size = {r["input"]: r for r in requests if 1 <= r["input"] % 64 <= 4}
        used = set()
        for line in (folder / "requested.check").read_text().splitlines():
            size, hit, hint = map(int, line.split())
            require(size in by_size and size not in used, line)
            row = by_size[size]
            require(0 <= hit == row["reused"] < hint == row["target"], row)
            used.add(size)
        for t in transitions:
            t["requested"] = int(t["before"] in used)
    return requests, transitions


def summary(profile, rows, transitions):
    for name, group in (
        ("offset_1_to_3", [x for x in transitions if x["risk"]]),
        ("other_offsets", [x for x in transitions if not x["risk"]]),
        ("test", transitions),
        ("all", rows),
    ):
        if not group:
            continue
        full = name == "all"
        first = [r["first_ms"] for r in group]
        yield {
            "profile": profile,
            "sample": name,
            "turns": len(group),
            "planned": "" if full else sum(x["aligned_as_planned"] for x in group),
            "selected_past_match": ""
            if full
            else sum(x["beyond_match"] or 0 for x in group),
            "reloads": sum(not x["reused"] for x in rows[2:])
            if full
            else sum(x["reload"] for x in group),
            "correct": sum(x["correct"] for x in group),
            "median_ms": median(first),
            "max_ms": max(first),
            "wait_s": round(sum(first) / 1000, 4),
            "client_s": round(sum(r["client_s"] for r in group), 4),
        }


def key_offsets(profile, transitions):
    """Keep offset 4 separate. One token beyond each block enters the MTP key."""
    for label, offsets in (
        ("inside", {1, 2, 3}),
        ("equal", {4}),
        ("earlier", {0, 5, 32, 63}),
        ("all", set(range(64))),
    ):
        group = [t for t in transitions if t["remainder"] in offsets]
        if not group:
            continue
        yield {
            "profile": profile,
            "region": label,
            "count": len(group),
            "late": sum(t["beyond_match"] or 0 for t in group),
            "equal": sum(t["at_match"] for t in group),
            "ineligible_keys": sum(t["key_overrun"] for t in group),
            "no_new_state": sum(not t["found"] for t in group),
            "reloads": sum(t["reload"] for t in group),
            "correct": sum(t["correct"] for t in group),
            "max_ms": max(t["first_ms"] for t in group),
            "wait_s": round(sum(t["first_ms"] for t in group) / 1000, 3),
            "client_s": round(sum(t["client_s"] for t in group), 3),
        }


def pairs(runs):
    (left, checks), (right, control) = runs
    observations = list(chat.pairs(left, right))[4:]
    for a, b, p in zip(checks, control, observations, strict=True):
        require(
            (a["turn"], a["log"], a["asked"]) == (b["turn"], b["log"], b["asked"])
            and p["case"] == "pair-1-0-" + str(a["turn"] - 1),
            a,
        )
        yield {
            "turn": a["turn"],
            "wanted": a["asked"] % 64,
            "identical_input_ids": int(a["digest"] == b["digest"]),
            **p,
            **{
                prefix + "_" + key: x[key]
                for prefix, x in (("base", a), ("more", b))
                for key in ("remainder", "common", "target", "found", "beyond_match")
            },
        }
