"""Recompute the follow-up timing table and compare only identical prompts."""

import csv
import sys
from statistics import median

from compare import read
from paired import metrics, root

write_cases = ("new_code", "writing")
edit_cases = ("edits", "fresh")
extra_cases = ("holdout", "mixed")


def grouped(first, tag, work):
    for suite in work:
        for source in (first, tag):
            if not (root / f"{source}-{suite}.jsonl").is_file():
                return []
    return [row for s in work for row in metrics(first, tag, s)]


def summarize(tag, title, rows):
    totals = [sum(r[t + "_ms"] for r in rows) / 1000 for t in ["first", "second"]]
    rate = median(r["second_decode"] for r in rows)
    n = sum(r["second_tokens"] for r in rows)
    traces = {s: read(tag, s) for s in {r["suite"] for r in rows}}
    samples = [traces[r["suite"]][r["case"] - 1] for r in rows]
    chunks = sum(len(r["requests"][0]["chunks"]) for r in samples)
    ttft = sum(r["ttft_ms"] for r in samples)
    return {
        "tag": tag,
        "reference": rows[0]["first"],
        "set": title,
        "n": len(rows),
        "same_as_reference": sum(r["same_text"] for r in rows),
        "equal_python_ast": sum(r["same_python_ast"] for r in rows)
        if not any(r["suite"] == "mixed" for r in rows)
        else "",
        "tokens": n,
        "seconds": round(totals[1], 4),
        "ref_seconds": round(totals[0], 4),
        "speedup": round(totals[0] / totals[1], 4),
        "median_decode_tokens_s": round(rate, 2),
        "overall_tokens_s": round(n / totals[1], 2),
        "median_ttft_ms": round(median(r["ttft_ms"] for r in samples), 2),
        "ttft_sum_s": round(ttft / 1000, 4),
        "chunks": chunks,
        "tokens_per_event": round(n / chunks, 3),
        "max_cached_tokens": max(r["requests"][0].get("cached") or 0 for r in samples),
    }


def take_11(rows):
    return [r for r in rows if not (r["suite"] == "writing" and r["case"] == 5)]


def main(tags):
    selected = []
    for tag in tags:
        for first, title, work in [
            ("qmatch", "edits", edit_cases),
            ("qleanb", "edits", edit_cases),
            ("qmatch", "generation", write_cases),
            ("qe3b", "generation", write_cases),
            ("holdplain", "transfer", ("transfer",)),
            ("holdnative", "transfer", ("transfer",)),
            ("holdnativeb", "transfer", ("transfer",)),
            ("holdbase", "unseen", extra_cases),
            ("holdold", "unseen", extra_cases),
            ("holdoldb", "unseen", extra_cases),
        ]:
            group = grouped(first, tag, work)
            if not group:
                continue
            if title in ("edits", "transfer"):
                selected.append(summarize(tag, title, group))
                continue
            if title == "unseen":
                selected.append(summarize(tag, "unseen_python", group[:6]))
                selected.append(summarize(tag, "unseen_rust_ts", group[6:]))
                kept = group
            else:
                selected.append(summarize(tag, "generation_12", group))
                selected.append(summarize(tag, "first_6", group[:6]))
                kept = take_11(group)
                title = "generation_11"
            selected.append(summarize(tag, title, kept))
            same = [r for r in kept if r["same_text"]]
            if same:
                selected.append(summarize(tag, title + "_matched", same))
    if not selected:
        raise SystemExit(
            "No completed suite for the selected tags. Confirm the trace directory and names."
        )
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(selected[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(selected)


if __name__ == "__main__":
    defaults = sorted(
        {
            p.name.removesuffix(suffix)
            for suffix in (
                "-edits.jsonl",
                "-writing.jsonl",
                "-holdout.jsonl",
                "-transfer.jsonl",
            )
            for p in root.glob("*" + suffix)
        }
    )
    main(sys.argv[1:] or defaults)
