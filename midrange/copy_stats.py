"""Pair vLLM page-copy runs at identical precision, inputs and decoding settings."""

import json
from pathlib import Path
from statistics import median

import page_copy

DATA = Path(__file__).resolve().parent / "data"
ARMS = [("followup", "copies", 576), ("int8", "copies8", 1152)]


def observations(groups, matched, first):
    for source, target, block in ARMS:
        for (tag, suite), changed in sorted(groups.items()):
            if tag != target:
                continue
            original = groups[source, suite]
            matched(original, changed)
            for old, new in zip(original, changed, strict=True):
                reused = new["reused"]
                miss = new["input_tokens"] - reused
                if old["reused"] != reused:
                    kind = "different"
                elif not reused:
                    kind = "cold"
                elif miss > 128:
                    kind = "long"
                elif reused % block:
                    kind = "partial"
                else:
                    kind = "aligned"
                yield {
                    "profile": tag,
                    "baseline": source,
                    "suite": suite,
                    "case": new["case"],
                    "input": new["input_tokens"],
                    "page": block,
                    "hit": kind,
                    "new": miss,
                    "old_reuse": old["reused"],
                    "new_reuse": reused,
                    "same_text": int(old["reply"] == new["reply"]),
                    "same_stop": int(old["finish"] == new["finish"]),
                    "same_count": int(old["generated"] == new["generated"]),
                    "old_prefill_ms": round(old["prefill_ms"], 4),
                    "new_prefill_ms": round(new["prefill_ms"], 4),
                    "old_first_ms": round(first(old), 4),
                    "new_first_ms": round(first(new), 4),
                }


def summary(pairs):
    for source, target, block in ARMS:
        for kind in ("all", "partial", "aligned", "cold", "long", "different"):
            part = [
                p
                for p in pairs
                if p["profile"] == target and (kind == "all" or p["hit"] == kind)
            ]
            if not part:
                continue
            group = {
                "profile": target,
                "baseline": source,
                "page": block,
                "hit": kind,
                "pairs": len(part),
                "same_reuse": sum(p["hit"] != "different" for p in part),
                **{
                    k: sum(p[k] for p in part)
                    for k in ("same_text", "same_stop", "same_count")
                },
            }
            for key in ("prefill", "first"):
                a = [r[f"old_{key}_ms"] for r in part]
                b = [r[f"new_{key}_ms"] for r in part]
                d = [x - y for x, y in zip(a, b, strict=True)]
                group.update(
                    {
                        f"old_{key}_ms": round(median(a), 3),
                        f"new_{key}_ms": round(median(b), 3),
                        f"saved_{key}_ms": round(median(d), 3),
                        f"faster_{key}": sum(t > 0 for t in d),
                    }
                )
            yield group


def layout(record, require):
    """Recompute run counts and copied payload from the captured strides."""
    payload = 0
    for row in record["views"]:
        copies = row["copies"]
        shape = (2 * copies + 1, *row["shape"])
        strides = (row["pitch"], *row["strides"])
        require(len(shape) == len(strides) and copies > 0, row)
        perm = page_copy.order(shape, strides) or range(len(shape))
        for label, order in (("before", range(len(shape))), ("after", perm)):
            count = page_copy.runs_per_page(
                tuple(shape[i] for i in order), tuple(strides[i] for i in order)
            )
            require(count * copies == row[label], row)
        size = row["bytes"] * copies
        for n in row["shape"]:
            size *= n
        payload += size
    require(
        record["grid"][0] == sum(x["after"] for x in record["views"]), record["grid"]
    )
    return payload


def plans(require):
    data = list(map(json.loads, (DATA / "copies/plan.check").read_text().splitlines()))
    for _, profile, _ in ARMS:
        inputs = json.loads((DATA / profile / "first.json").read_text())
        payload = layout(inputs, require)
        for control in (False, True):
            group = [
                d for d in data if d["profile"] == profile and d["control"] == control
            ]
            require([d["trial"] for d in group] == list(range(15)), profile)
            before, after = [group[0][k] for k in ("original", "ordered")]
            require(after["bytes"] == payload, profile)
            require([after["runs"], after["tiles"]] == inputs["grid"], profile)
            require(after["runs"] == sum(v["after"] for v in inputs["views"]), profile)
            require(
                before["runs"]
                == sum(v["after" if control else "before"] for v in inputs["views"]),
                profile,
            )
            require(
                (before == after) == control and before["bytes"] == after["bytes"],
                profile,
            )
            old = [d["ms"]["original"] for d in group]
            new = [d["ms"]["ordered"] for d in group]
            require(min(*old, *new) > 0, profile)
            require(
                all(
                    d["matched"]
                    and d["compared_bytes"] > after["bytes"]
                    and d["original"] == before
                    and d["ordered"] == after
                    for d in group
                ),
                profile,
            )
            yield {
                "profile": profile,
                "layout": "ordered" if control else "observed",
                "trials": len(group),
                "bytes": before["bytes"],
                "compared_bytes": group[0]["compared_bytes"],
                "old_runs": before["runs"],
                "new_runs": after["runs"],
                "old_blocks": before["runs"] * before["tiles"],
                "new_blocks": after["runs"] * after["tiles"],
                "old_useful": before["useful"],
                "new_useful": after["useful"],
                "old_ms": round(median(old), 4),
                "new_ms": round(median(new), 4),
                "saved_ms": round(
                    median(a - b for a, b in zip(old, new, strict=True)), 4
                ),
            }
