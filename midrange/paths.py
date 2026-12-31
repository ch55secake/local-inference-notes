"""Relate each saved cache path to the requests in a captured rotation."""


def parse(file, rows, arm, require):
    steps = []
    pool = None
    policy = (
        "spread"
        if arm in ("spread0", "spread1", "spread2", "spread-old", "during0", "during1")
        else arm
    )
    for line in file.read_text().splitlines():
        fields = line.split()
        kind, values = fields[0], list(map(int, fields[1:]))
        if kind != "saved":
            require(len(values) == 3 and min(values) >= 0, line)
            steps.append((kind, *values))
            continue
        pages, anchor, revisited, count = values
        if pool is None:
            pool = count
        row = next(rows, None)
        require(row is not None, (file, "unexpected cache record"))
        require(
            pages == (row["input_tokens"] + 575) // 576
            and pool == count
            and revisited in (0, 1)
            and 0 <= anchor <= 3 * pages // 5,
            line,
        )
        if (
            (policy == "spread" and arm != "spread-old")
            or row["case"].startswith("project-")
            and file.name == "projects.check"
        ):
            if row.get("step") == 1:
                require(not steps, (file, row["case"], "stale previous file"))
            if row.get("step") == 2:
                require(
                    steps and all(e[0] == "busy" for e in steps),
                    (file, row["case"], "stale second path"),
                )
        occupied, estimates, moved, extras = [], [], [], []
        for name, a, b, c in steps:
            if name == "busy":
                require(
                    policy in ("trio", "anchors", "spread")
                    and a <= b == pool
                    and c == int(row.get("policy") != "one"),
                    line,
                )
                occupied.append(a)
            elif name == "extra":
                require(
                    policy in ("anchors", "spread")
                    and row.get("policy") in ("anchors", "spread")
                    and max(b, c) <= a <= 4,
                    line,
                )
                extras.append((a, b, c))
            elif name == "promoted":
                require(arm == "history" and 0 < a <= b and c <= b + 3, line)
                moved.append(c)
            else:
                require(
                    policy in ("resident", "trio", "anchors", "spread")
                    and name in ("short", "both")
                    and (name == "both") == (a <= b)
                    and pool == b
                    and (name == "both" or c == 0)
                    and c <= b
                    and row.get("policy") != "one",
                    line,
                )
                estimates.append(a)
                moved.append(c)
        if row.get("policy") in ("anchors", "spread"):
            budgets = [min(4, (pool - a) // 6) for a in estimates if a <= pool]
            require(
                [e[0] for e in extras] == budgets, (file, row["case"], "anchor checks")
            )
        if (
            policy in ("trio", "anchors", "spread")
            and row.get("visit") == 1
            and row["document"] == "C"
        ):
            # A missing trace would otherwise make an inactive control look
            # like a policy that was enabled but had no blocks left to move.
            require(occupied, (file, row["case"], "missing policy flag"))
            require(
                len(moved) == (len(occupied) if row["policy"] != "one" else 0),
                (file, row["case"], "missing or unexpected priority attempts"),
            )
        yield {
            "profile": arm,
            "case": row["case"],
            "input": row["input_tokens"],
            "reused": row["reused"],
            "pool_blocks": pool,
            "in_use_max": max(occupied, default=None),
            "estimated_need": max(estimates, default=None),
            "priority_attempts": len(moved),
            "nonzero": sum(n > 0 for n in moved),
            "moved_first": moved[0] if moved else None,
            "moved_last": moved[-1] if moved else None,
            "anchor_pages": anchor,
            "extra_attempts": len(extras),
            "extra_old_max": max((e[1] for e in extras), default=None),
            "extra_recent_max": max((e[2] for e in extras), default=None),
        }
        steps.clear()
    require(not steps and next(rows, None) is None, file)


def summary(groups, root, require):
    for i in range(2):
        arm, stem = f"during{i}", f"keep{i}"
        if (arm, stem) in groups:
            # Both arms use spread on completed files. In-flight moves are
            # logged separately and verified in shift_stats.
            entries = ({**row, "policy": "spread"} for row in groups[arm, stem])
            yield from parse(root / arm / (stem + ".check"), entries, arm, require)
    for arm in (
        "history",
        "resident",
        "trio",
        "anchors",
        "spread0",
        "spread1",
        "spread2",
    ):
        if (arm, "rotation") in groups:
            rows = groups[arm, "rotation"] + groups[arm, "edits"]
            yield from parse(root / arm / "prior.check", iter(rows), arm, require)
        for suite in ("switches", "projects", "shift0", "shift1", "shift2"):
            if (arm, suite) in groups:
                yield from parse(
                    root / arm / (suite + ".check"),
                    iter(groups[arm, suite]),
                    arm,
                    require,
                )


def check_controls(groups, root, require):
    """Preserve the rejected HTTP flag trial and the corrective server checks."""
    bad = (root / "flags.check").read_text().splitlines()
    require(
        sum(x.startswith("saved ") for x in bad) == len(groups["trio", "flags"]) == 11
        and all(x.startswith(("busy ", "saved ")) for x in bad)
        and all(x.endswith(" 0") for x in bad if x.startswith("busy "))
        and bad[-1].startswith("busy "),
        "The last proposal was cancelled partway through prefill",
    )
    for stem in ("flagtest", "flagcheck"):
        trials = list(
            parse(
                root / (stem + ".check"),
                iter(groups["trio", stem]),
                "trio",
                require,
            )
        )
        first, second = trials
        require(first["priority_attempts"] == 0, first)
        # The cancelled prefill left no previous path on the first probe.
        require((first["in_use_max"] is None) == (stem == "flagtest"), first)
        require(second["priority_attempts"] == second["nonzero"] == 4, second)
