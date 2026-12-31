"""Audit the three log sequences and replay each spacing choice on the CPU."""

import itertools

import active_states
import placement
import shift_trial
from report import require

POLICIES = shift_trial.POLICIES
DURING_POLICIES = shift_trial.DURING_POLICIES


def validate(rows, block, recover, inputs, *, completed=27, during=False):
    files, prefixes = {}, {}
    require(3 <= completed <= 27 and len(rows) == completed, ("shift", block))
    for row in rows[:3]:
        trial = row["trial"]
        base, keys = recover(trial, row["size"], row["lines"], row["sha256"])
        files[trial] = base, keys, row["lines"]
        prefixes[trial] = row["prefix"]
    plan = shift_trial.schedule(block, files, during)
    if completed < 27:
        plan = itertools.islice(plan, completed)
    for row, (info, body, suffix, answer, _) in zip(rows, plan, strict=True):
        require(all(row[k] == v for k, v in info.items()), row["case"])
        require(
            row["prefix"] == prefixes[row["trial"]]
            and 0 < row["prefix"] < row["size"]
            and row["drafts"] == 4,
            row["case"],
        )
        if row["visit"] == 1:
            require(
                row["reused"] == 0 and row["input_tokens"] == row["size"], row["case"]
            )
        if row["visit"] == 2:
            # Counted text excludes the template. Allow less than one extra
            # 64-token match unit for its opening and boundary tokenization.
            require(row["reused"] < row["prefix"] + 64, row["case"])
        inputs(row, body + suffix, answer, 24, 0, 751)


def gap_cost(points, end):
    return sum((b - a) ** 2 for a, b in itertools.pairwise((0, *points, end)))


def audit(file, rows):
    def pages(text):
        return tuple(map(int, text.split(","))) if text != "-" else ()

    marks = iter(file.with_suffix(".placements").read_text().splitlines())
    steps = iter(rows)
    row = next(steps)
    for line in file.read_text().splitlines():
        if line.startswith("saved "):
            row = next(steps, None)
        elif line.startswith("extra ") and row["policy"] in ("spread", "during"):
            cap, old, new = map(int, line.split()[1:])
            for position, moved in (("older", old), ("recent", new)):
                record = next(marks)
                raw, points, best = record.rsplit(" ", 2)
                end, limit, count = map(int, raw.split())
                full = pages(points)
                chosen = pages(best)
                require(
                    tuple(sorted(set(full))) == full
                    and limit == cap
                    and count == moved <= len(chosen)
                    and chosen == placement.select(full, end, limit),
                    record,
                )
                nearest = full[max(0, len(full) - cap) :]

                def replay(xs, end=end):
                    return round(gap_cost(xs, end) / (2 * end), 6)

                require(gap_cost(chosen, end) <= gap_cost(nearest, end), record)
                yield {
                    "case": row["case"],
                    "path": position,
                    "pages": end,
                    "limit": limit,
                    "available": len(full),
                    "positions": " ".join(map(str, full)),
                    "moved": moved,
                    "chosen": " ".join(map(str, chosen)),
                    "tail_expected_pages": replay(nearest),
                    "spread_expected_pages": replay(chosen),
                }
    require(row is None and next(marks, None) is None, file)


def coverage(rows, decisions, policy="spread"):
    """Describe the last priority decisions before each of three edits.

    A change follows two intervening documents. During the second prefill
    the document about to change is the older of the two previous paths.
    The approximate prefix omits chat formatting. This is a diagnostic,
    never an additional source of information for the placement policy.
    """
    spaced = [r for r in rows if r["policy"] == policy]
    require(len(spaced) == 9, "spread schedule")
    for i in range(3, 6):
        original, previous, edited = spaced[i - 3], spaced[i - 1], spaced[i]
        picks = [
            s
            for s in decisions
            if s["case"] == previous["case"] and s["path"] == "older"
        ]
        end = (original["input_tokens"] + 575) // 576
        require(
            picks
            and all(x["pages"] == end for x in picks)
            and original["document"] == edited["document"]
            and edited["visit"] == 2,
            edited["case"],
        )
        start, final = picks[0], picks[-1]
        before = edited["prefix"]

        def earlier(text, before=before):
            return max(
                (p * 576 for p in map(int, text.split()) if p * 576 <= before),
                default=0,
            )

        yield {
            "case": edited["case"],
            "file": edited["document"],
            "pages": end,
            "prefix": before,
            "previous": previous["case"],
            "decisions": len(picks),
            "initial_candidates": start["available"],
            "final_candidates": final["available"],
            "initial_before": earlier(start["positions"]),
            "final_before": earlier(final["positions"]),
            "chosen_before": earlier(final["chosen"]),
            "reused": edited["reused"],
        }


def compare(rows, matched, first, total, policies=POLICIES):
    arms = [[x for x in rows if x["policy"] == p] for p in policies]
    for visits in zip(*arms, strict=True):
        base = visits[0]
        for other in visits[1:]:
            matched([base], [{**other, "case": base["case"]}])
        require(len({x["salt"] for x in visits}) == len(policies), base["case"])
        out = {
            "block": base["scenario"],
            "step": base["step"],
            "visit": base["visit"],
            "file": base["document"],
            "input": base["input_tokens"],
            "permille": base["permille"],
            "prefix": base["prefix"],
            "same_reply": int(len({x["reply"] for x in visits}) == 1),
        }
        for row in visits:
            values = {
                "reused": row["reused"],
                "first_ms": round(first(row), 3),
                "total_ms": round(1000 * total([row]), 3),
                "correct": int(row["correct"]),
            }
            out.update({row["policy"] + "_" + k: v for k, v in values.items()})
        yield out


def summary(block, rows, total, policies=POLICIES):
    for key in policies:
        chosen = [x for x in rows if x["policy"] == key]
        out = {
            "block": block,
            "policy": key,
            "visits": len(chosen),
            "correct": sum(r["correct"] for r in chosen),
        }
        for visit, category in enumerate(("open", "edit", "follow"), 1):
            subset = [r for r in chosen if r["visit"] == visit]
            out.update(
                {
                    category + "_hits": sum(x["reused"] > 0 for x in subset),
                    category + "_tokens": sum(x["reused"] for x in subset),
                    category + "_s": round(total(subset), 6),
                }
            )
        out["return_s"] = round(total([r for r in chosen if r["visit"] > 1]), 6)
        out["all_s"] = round(total(chosen), 6)
        yield out


def tables(groups, root, directory, csv_file, matched, first, total):
    records, comparisons, decisions, estimates = [], [], [], []
    changes = []
    for i in range(3):
        name, stem = f"spread{i}", f"shift{i}"
        if (name, stem) not in groups:
            continue
        rows = groups[name, stem]
        records.extend(rows)
        results = list(audit(root / name / (stem + ".check"), rows))
        require(results, stem)
        decisions.extend(results)
        changes.extend(coverage(rows, results))
        comparisons.extend(compare(rows, matched, first, total))
        estimates.extend(summary(stem, rows, total))
    if records:
        if len(records) == 81:
            estimates.extend(summary("pooled", records, total))
        csv_file(directory / "shift_pairs.csv", comparisons)
        csv_file(directory / "shift_summary.csv", estimates)
        csv_file(directory / "spacing.csv", decisions)
        csv_file(directory / "coverage.csv", changes)


def during_audit(file, rows):
    """Replay each selection and tie it to the request which produced it."""
    steps = iter(rows)
    row = next(steps)
    count = 0
    moved_total = 0
    last = -1
    for line in file.read_text().splitlines():
        tag, *fields = line.split()
        require(row is not None, line)
        if tag == "saved":
            page_count, _, _, pool = map(int, fields)
            require(
                pool == 329 and page_count == (row["input_tokens"] + 575) // 576, line
            )
            if row["policy"] == "spread" or row["step"] == 1:
                require(count == 0, line)
            if row["policy"] == "during" and row["step"] == 3:
                require(count and moved_total > 0, "no active state promoted")
            row = next(steps, None)
            last = -1
            count = moved_total = 0
            continue
        require(row["policy"] == "during" and tag in ("current", "previous"), line)
        needed, others, reached, pages, cap, moved = map(int, fields[:6])
        points, best = (
            tuple(map(int, f.split(","))) if f != "-" else () for f in fields[6:]
        )
        require(
            len(fields) == 8
            and points == tuple(sorted(set(points)))
            and 0 <= reached < pages
            and all(0 < p <= reached for p in points)
            and best == placement.select(points, pages, cap)
            and 0 <= moved <= len(best)
            and others == (1 if row["step"] == 2 else 2),
            line,
        )
        if tag == "current":
            require(
                cap == active_states.allowance(329, needed, others)
                and pages == (row["input_tokens"] + 575) // 576
                and reached >= last,
                line,
            )
            last = reached
            moved_total += moved
        else:
            require(others == 1 and pages == 57 and cap == 4, line)
        count += 1
        yield {
            "case": row["case"],
            "path": tag,
            "estimated_blocks": needed,
            "others": others,
            "known_to_page": reached,
            "pages": pages,
            "limit": cap,
            "available": len(points),
            "moved": moved,
            "chosen": " ".join(map(str, best)),
        }
    require(row is None and count == 0, file)


def during_tables(groups, root, directory, csv_file, matched, first, total):
    rules = DURING_POLICIES
    records, decisions, estimates, observations, changes = [], [], [], [], []
    for i in range(2):
        name, stem = f"during{i}", f"keep{i}"
        if (name, stem) not in groups:
            continue
        samples = groups[name, stem]
        place = root / name / (stem + ".check")
        results = list(audit(place, samples))
        for policy in rules:
            changes.extend(coverage(samples, results, policy))
        decisions.extend(during_audit(place.with_suffix(".live"), samples))
        observations.extend(compare(samples, matched, first, total, rules))
        records.extend(samples)
        estimates.extend(summary(stem, samples, total, rules))
    if records:
        if len(records) == 36:
            estimates.extend(summary("pooled", records, total, rules))
        csv_file(directory / "during_moves.csv", decisions)
        csv_file(directory / "during_pairs.csv", observations)
        csv_file(directory / "during_coverage.csv", changes)
        csv_file(directory / "during_summary.csv", estimates)
