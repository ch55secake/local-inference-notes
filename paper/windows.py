"""Generate the long-context note's numerical tables from the raw observations."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context"))
import report


def table(name, rows):
    body = "\n".join(" & ".join(str(x) for x in row) + r" \\" for row in rows)
    return "\\newcommand{\\" + name + "}{%\n" + body + "\n}\n"


def make():
    groups = {
        "stride": "Stride, 4096",
        "fa2": "FlashAttention 2",
        "triton": "Triton",
        "fi": "FlashInfer",
        "mix3": "Mixed",
        "aligned": "Mixed, finer matching",
        "int8a": "INT8 cache",
        "tuned": "Tuned kernel",
        "expanded": "INT8, layer expansion",
    }
    context = {(r["profile"], r["input"]): r for r in report.windows()}
    rows = []
    for k in (3072, 8192, 16384, 32768, 65536, 130048):
        a = context["fa2", k]
        b = context["aligned", k]
        rows.append(
            (
                f"{k:,}",
                f"{b['prefill_s']:.2f}",
                f"{b['first_s']:.2f}",
                f"{b['min_reuse']:,}",
                f"{b['cached_ms']:.0f}",
                f"{a['note_streaming']:.1f}",
                f"{b['note_streaming']:.1f}",
            )
        )
    out = "% Generated from context/data by paper/windows.py\n"
    out += table("ReadingRows", rows)
    rows = []
    for r in report.chats():
        rows.append(
            (
                groups[r["profile"]],
                f"{r['output']:,}",
                f"{r['seconds']:.2f}",
                f"{r['overall']:.1f}",
                f"{r['first_ms']:.1f}",
                r["identical"],
            )
        )
    out += table("EverydayRows", rows)
    items = {(x["profile"], x["tokens"], x["width"]): x for x in report.copies()}
    rows = []
    for n in (166, 8329, 32905):
        for width in (3, 4):
            a = items["control", n, width]
            b = items["mix3", n, width]
            rows.append(
                (
                    f"{n:,}",
                    width,
                    f"{a['streaming']:.1f}",
                    f"{b['streaming']:.1f}",
                    f"{b['streaming'] / a['streaming']:.2f}" + r"$\times$",
                    f"{1000 * a['repeat_seconds']:.0f}",
                    f"{1000 * b['repeat_seconds']:.0f}",
                )
            )
    out += table("CopyRows", rows)
    names = {
        "mix3": "Default",
        "fine": "Partial boundary",
        "coarse": "Page boundary",
        "aligned": "Page and tail",
    }
    sections = list(report.branches())
    rows = []
    for key, name in names.items():
        g = {r["turn"]: r for r in sections if r["profile"] == key}
        rows.append(
            (
                name,
                g["another"]["hits"],
                f"{g['another']['median_first_ms']:,.0f}",
                f"{g['later']['median_first_ms']:,.0f}",
                g["revised"]["hits"],
                sum(x["correct"] for x in g.values()),
            )
        )
    out += table("BranchRows", rows)
    rows = []
    for r in report.followup_summary():
        rows.append(
            (
                "With hint" if r["arm"] == "hint" else "Without hint",
                r["hits"],
                f"{r['first_ms']:,.0f}",
                f"{r['next_ms']:,.0f}",
                f"{r['total_s']:.2f}",
                r["correct"],
            )
        )
    out += table("FollowRows", rows)
    rows = []
    for r in report.matched():
        rows.append(
            (
                r["pair"] + 1,
                f"{r['size']:,}",
                r["extra"],
                "hint" if r["hint_first"] else "usual",
                f"{r['plain_next_ms']:,.0f}",
                f"{r['hint_next_ms']:,.0f}",
                f"{r['hint_reused']:,}",
            )
        )
    out += table("FileRows", rows)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "windows.tex")
    p.parse_args().out.write_text(make())
