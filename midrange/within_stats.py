"""Reconstruct the within-worker randomized copy planner comparison."""

from statistics import median

import within
from workload import SIZES, question


def validate(rows, recover, require, inputs):
    require(len(rows) == len(SIZES) * (4 + 4 * within.PAIRS), "trial count")
    for size in SIZES:
        observed = [r for r in rows if r["size"] == size]
        first = observed[0]
        n = within.length(size)
        doc, keys = recover(within.TRIAL, n, first["lines"], first["sha256"])
        require(first["reused"] == 0, first["case"])
        for row, conditions in zip(observed, within.design(size), strict=True):
            trial, offset, slot, ordered = conditions
            meta = within.description(size, *conditions)
            require(
                row["case"] == f"{size}-{trial}-{offset}-{slot}"
                and row["lines"] == first["lines"]
                and row["input_tokens"] == n + offset
                and row["drafts"] == 4
                and all(row[k] == v for k, v in meta.items())
                and row["ordered_views"] == row["views"] * ordered
                and 0 <= row["views"] <= row["runs"] <= row["payload"]
                and bool(row["views"]) == bool(row["payload"]),
                row["case"],
            )
            inputs(
                row,
                doc + " ok" * offset + question("willow"),
                keys["willow"],
                24,
                0,
                751,
            )


def pairs(groups, first, require):
    for (tag, stem), rows in sorted(groups.items()):
        if stem != "within":
            continue
        for size in SIZES:
            for trial in range(within.PAIRS):
                for kind in ("partial", "aligned"):
                    before, after = sorted(
                        (
                            r
                            for r in rows
                            if r["size"] == size
                            and r["trial"] == trial
                            and r["kind"] == kind
                        ),
                        key=lambda x: x["ordered"],
                    )
                    require(before["sha256"] == after["sha256"], before["case"])
                    yield {
                        "profile": tag,
                        "size": size,
                        "offset": kind,
                        "trial": trial,
                        "first": "original" if before["slot"] == 0 else "ordered",
                        "input": before["input_tokens"],
                        "old_reused": before["reused"],
                        "new_reused": after["reused"],
                        "same_reuse": int(before["reused"] == after["reused"]),
                        "same_views": int(before["views"] == after["views"]),
                        "same_bytes": int(before["payload"] == after["payload"]),
                        "same_reply": int(before["reply"] == after["reply"]),
                        "both_correct": int(before["correct"] and after["correct"]),
                        **{
                            f"{key}_{field}": row[field]
                            for key, row in [("old", before), ("new", after)]
                            for field in ("views", "runs", "payload", "prefill_ms")
                        },
                        "old_first_ms": first(before),
                        "new_first_ms": first(after),
                    }


def summarize(series):
    for tag in sorted({r["profile"] for r in series}):
        for size in (*SIZES, "all"):
            for offset in ("partial", "aligned"):
                sample = [
                    r
                    for r in series
                    if r["profile"] == tag
                    and (size == "all" or r["size"] == size)
                    and r["offset"] == offset
                ]
                record = {
                    "profile": tag,
                    "size": size,
                    "offset": offset,
                    "pairs": len(sample),
                    "original_first": sum(x["first"] == "original" for x in sample),
                    **{
                        key: sum(r[key] for r in sample)
                        for key in (
                            "same_reuse",
                            "same_views",
                            "same_bytes",
                            "same_reply",
                            "both_correct",
                        )
                    },
                    "matched_suffix": sum(
                        r["input"] - r["old_reused"]
                        == r["input"] - r["new_reused"]
                        == 32
                        for r in sample
                    ),
                }
                for field in ("runs", "payload", "prefill_ms", "first_ms"):
                    old = [r["old_" + field] for r in sample]
                    new = [r["new_" + field] for r in sample]
                    record["old_" + field] = round(median(old), 3)
                    record["new_" + field] = round(median(new), 3)
                    if field.endswith("_ms"):
                        differences = [a - b for a, b in zip(old, new, strict=True)]
                        record["saved_" + field] = round(median(differences), 3)
                        record["wins_" + field[:-3]] = sum(x > 0 for x in differences)
                yield record


def check_transcription(rows, recover, require, inputs):
    require(len(rows) == 42, "transcription count")
    for size in SIZES:
        test = [r for r in rows if r["size"] == size]
        first = test[0]
        base, _ = recover(
            within.TRIAL, within.length(size), first["lines"], first["base_sha256"]
        )
        for row, (trial, slot, drafts) in zip(
            test, within.copy_order(size), strict=True
        ):
            require(
                row["case"] == f"{size}-repeat-{trial}-{slot}"
                and (row["trial"], row["slot"], row["drafts"]) == (trial, slot, drafts)
                and row["salt"] == f"within-{size}"
                and row["kind"] == "copy"
                and row["lines"] == first["lines"]
                and row["base_sha256"] == first["base_sha256"]
                and row["input_tokens"] == first["input_tokens"]
                and row["views"] == row["ordered_views"],
                row["case"],
            )
            inputs(row, base + within.SUFFIX, within.REFERENCE, 256, 0, 11438)


def transcription(groups, first, total, streaming, require):
    for (tag, stem), rows in sorted(groups.items()):
        if stem != "recopy":
            continue
        for size in (*SIZES, "all"):
            sample = [
                x
                for x in rows
                if x["trial"] >= 0 and (size == "all" or x["size"] == size)
            ]
            for x in sample:
                warm = next(y for y in groups[tag, "within"] if y["size"] == x["size"])
                require(x["base_sha256"] == warm["sha256"], x["case"])
            four, seven = ([x for x in sample if x["drafts"] == k] for k in (4, 7))
            matched = list(zip(four, seven, strict=True))
            require(
                all(
                    a["sha256"] == b["sha256"] and a["trial"] == b["trial"]
                    for a, b in matched
                ),
                tag,
            )
            yield {
                "profile": tag,
                "size": size,
                "pairs": len(matched),
                "four_first": sum(x["slot"] == 0 for x in four),
                "same_reuse": sum(a["reused"] == b["reused"] for a, b in matched),
                "same_reply": sum(a["reply"] == b["reply"] for a, b in matched),
                "both_exact": sum(
                    a["reply"] == b["reply"] == within.REFERENCE for a, b in matched
                ),
                "seven_wins": sum(total([a]) > total([b]) for a, b in matched),
                "four_tps": round(streaming(four), 2),
                "seven_tps": round(streaming(seven), 2),
                "four_first_ms": round(median(map(first, four)), 3),
                "seven_first_ms": round(median(map(first, seven)), 3),
                "four_total_ms": round(median(total([r]) * 1000 for r in four), 3),
                "seven_total_ms": round(median(total([r]) * 1000 for r in seven), 3),
                "saved_ms": round(
                    median((total([a]) - total([b])) * 1000 for a, b in matched), 3
                ),
            }
