"""Compare ordinary workloads before and after indexing in-page checkpoints."""

from statistics import median

from workload import SIZES


def summary(groups, matched, first, total):
    for earlier, indexed in (
        ("copies", "edge"),
        ("copies8", "edge8"),
        ("edge", "grain"),
        ("edge", "offset16"),
    ):
        sessions = {}
        for (arm, suite), before in sorted(groups.items()):
            if arm != earlier or (indexed, suite) not in groups:
                continue
            after = groups[indexed, suite]
            matched(before, after)
            sessions[suite] = list(zip(before, after, strict=True))
        if sessions:
            sessions["all"] = [pair for rows in sessions.values() for pair in rows]
        if "inputs" in sessions:
            sessions["loads"] = [
                (a, b) for a, b in sessions["inputs"] if not b["index"]
            ]
            for kind in ("single", "chat", "both"):
                for n in (*SIZES, 0):
                    sessions[f"cached-{kind}-{n or 'all'}"] = [
                        (a, b)
                        for a, b in sessions["inputs"]
                        if b["index"]
                        and b["use_blocks"]
                        and (kind == "both" or b["kind"] == kind)
                        and (not n or b["size"] == n)
                    ]
        for suite, pairs in sessions.items():
            old, new = map(list, zip(*pairs, strict=True))
            yield {
                "profile": indexed,
                "baseline": earlier,
                "suite": suite,
                "pairs": len(pairs),
                "same_text": sum(x["reply"] == y["reply"] for x, y in pairs),
                "same_finish": sum(x["finish"] == y["finish"] for x, y in pairs),
                "same_tokens": sum(x["generated"] == y["generated"] for x, y in pairs),
                "more_reused": sum(x["reused"] < y["reused"] for x, y in pairs),
                "less_reused": sum(x["reused"] > y["reused"] for x, y in pairs),
                "delta_reused": sum(y["reused"] - x["reused"] for x, y in pairs),
                "old_median_ms": round(median(map(first, old)), 3),
                "new_median_ms": round(median(map(first, new)), 3),
                "old_wait_s": round(sum(map(first, old)) / 1000, 4),
                "new_wait_s": round(sum(map(first, new)) / 1000, 4),
                "old_total_s": round(total(old), 4),
                "new_total_s": round(total(new), 4),
                "first_faster": sum(first(x) > first(y) for x, y in pairs),
            }
