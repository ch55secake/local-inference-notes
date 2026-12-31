"""Check each changed file and summarize the cost of matching shorter prefixes."""

from statistics import median

import offset_trial as trial


def validate(rows, inputs, require):
    per_file = 1 + 3 * trial.REVISIONS
    require(len(rows) == len(trial.SIZES) * per_file, "offset length")
    for i, size in enumerate(trial.SIZES):
        group = rows[i * per_file : (i + 1) * per_file]
        n = trial.target(size)
        first = group[0]
        position = first["position"]
        require(
            0 < first["padding"] < 128 and n - 512 < position < n - 128, first["case"]
        )
        plans = trial.tasks(size, first["lines"], first["padding"])
        for row, (info, doc, tail, answer) in zip(group, plans, strict=True):
            require(
                all(row[k] == v for k, v in info.items())
                and row["position"] == position
                and row["drafts"] == 4,
                row["case"],
            )
            inputs(row, doc + tail, answer, 24, 0, 751)
            if info["label"] == "willow":
                require(
                    row["input_tokens"] == n + info["offset"]
                    and row["reused"] <= position,
                    row["case"],
                )
            if info["kind"] == "open":
                require(row["reused"] == 0, row["case"])
            require(
                row["correct"]
                == (row["reply"].strip() == answer and row["finish"] == "stop"),
                row["case"],
            )


def summary(groups, matched, first, total, require):
    base = groups.get(("offset64", "offsets"))
    for arm in trial.PROFILES:
        rows = groups.get((arm, "offsets"))
        if rows is None:
            continue
        unit = int(arm[6:])
        require(all(r["reused"] % unit == 0 for r in rows), arm)
        if base is None:
            continue
        matched(base, rows)
        for size in (*trial.SIZES, 0):
            for kind in ("open", "change", "iris", "amber", "follow", "returns", "all"):
                pairs = [
                    (a, b)
                    for a, b in zip(base, rows, strict=True)
                    if (not size or b["size"] == size)
                    and (
                        kind == "all"
                        or b["kind"] == kind
                        or kind == b["label"]
                        or kind == "returns"
                        and b["revision"]
                    )
                ]
                before, after = map(list, zip(*pairs, strict=True))
                yield {
                    "unit": unit,
                    "band": size or "all",
                    "request": kind,
                    "requests": len(pairs),
                    "correct": sum(r["correct"] for r in after),
                    "identical": sum(a["reply"] == b["reply"] for a, b in pairs),
                    "more_reuse": sum(b["reused"] > a["reused"] for a, b in pairs),
                    "less_reuse": sum(b["reused"] < a["reused"] for a, b in pairs),
                    "delta_tokens": sum(b["reused"] - a["reused"] for a, b in pairs),
                    "faster_first": sum(first(b) < first(a) for a, b in pairs),
                    "faster_complete": sum(total([b]) < total([a]) for a, b in pairs),
                    "first_median_ms": round(median(map(first, after)), 3),
                    "first_total_s": round(sum(map(first, after)) / 1000, 4),
                    "prefill_s": round(sum(r["prefill_ms"] for r in after) / 1000, 4),
                    "baseline_s": round(total(before), 4),
                    "total_s": round(total(after), 4),
                }
