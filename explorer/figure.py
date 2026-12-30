"""Generate the README figure from checked paired rates and step counts."""

import argparse
import csv
from html import escape
from pathlib import Path

V = Path(__file__).resolve().parents[1] / "vocabulary"
NAMES = {
    "english": "English",
    "output": "Output",
    "english+input": "English + input",
    "output+input": "Output + input",
}


def figure():
    with (V / "summary.csv").open() as f:
        groups = {
            r["setting"].split("@")[0]: r
            for r in csv.DictReader(f)
            if r["group"] == "new-edits" and r["run"] == "lists"
        }
    with (V / "observed.csv").open() as f:
        counts = {
            r["arm"]: r
            for r in csv.DictReader(f)
            if r["run"] == "lists" and r["group"] == "new-edits"
        }
    assert groups.keys() == counts.keys() == NAMES.keys()
    assert all(
        int(r["tokens"]) == 5194 and int(r["exact"]) == 18 for r in groups.values()
    )
    return chart(
        NAMES,
        groups,
        counts,
        20,
        title="How long did the same 24 edits take?",
        desc="Four proposals on Qwen3.5-4B. Adding prompt tokens to an output-based draft vocabulary reduced elapsed time from 19.78 to 15.88 seconds relative to English. All settings emitted the same 5,194 tokens.",
        heading="Same edits, fewer verification rounds",
        column="DRAFT LIST",
        caption="24 Python functions   ·   Four proposals per round   ·   5,194 identical output tokens   ·   18 exact edits",
    )


def copy_figure():
    lookup = V.parent / "lookup"
    names = {
        "english@4": "Neural × 4",
        "english+input@8": "Input + neural × 8",
        "native@8": "Native copy × 8",
        "weighted@8": "Weighted copy × 8",
    }
    with (lookup / "summary.csv").open() as f:
        groups = {r["setting"]: r for r in csv.DictReader(f) if r["group"] == "unseen"}
    assert groups.keys() == names.keys()
    counts = {key: {"steps": item["draft_steps"]} for key, item in groups.items()}
    with (lookup / "choice.csv").open() as f:
        cases = [r for r in csv.DictReader(f) if r["group"] == "unseen"]
    assert len(cases) == 24 and sum(int(r["always_exact"]) for r in cases) == 17
    assert all(
        int(r["unique_id_sequences"]) == int(r["unique_answers"]) == 1 for r in cases
    )
    assert all(
        int(r["tokens"]) == 13354 and int(r["stopped"]) == 48 for r in groups.values()
    )
    return chart(
        names,
        groups,
        counts,
        55,
        title="How long do 24 function edits take in two passes?",
        desc="The same greedy Sprint target checks all four drafts. Native lookup took 27.75 seconds, compared with 35.42 for a neural draft adapted to the input and 27.21 for weighted copying.",
        heading="Copying the source shortens each round",
        column="PROPOSALS",
        caption="24 Python functions   ·   Two passes   ·   13,354 identical output tokens per setting   ·   17 exact edits per pass",
    )


def chart(names, groups, counts, extent, *, title, desc, heading, column, caption):
    bg, ink, muted, line = "#f7f8f5", "#152e34", "#4e6568", "#d7e0dc"
    blue, green = "#33649f", "#087555"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="1032" height="348" viewBox="0 0 1032 348">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<rect x="1" y="1" width="1030" height="346" rx="16" fill="{bg}" stroke="{line}"/>',
        '<g font-family="Inter, -apple-system, BlinkMacSystemFont, Arial, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, size=18, color=ink, weight=400, anchor="start", track=0):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" letter-spacing="{track}">{escape(str(s))}</text>'
        )

    def rule(y):
        parts.append(
            f'<path d="M32 {y}H1000" fill="none" stroke="{line}" stroke-width="1"/>'
        )

    text(32, 43, heading, 26, weight=650)
    text(998, 42, "QWEN3.5-4B   /   RTX 3060", 14, muted, 600, "end", 1.15)
    rule(64)
    for x, s, a in [
        (32, column, "start"),
        (243, "TOTAL TIME", "start"),
        (842, "ROUNDS", "end"),
        (998, "TOKENS / S", "end"),
    ]:
        text(x, 95, s, 14, muted, 600, a, 1.15)
    for i, (key, name) in enumerate(names.items()):
        r = groups[key]
        secs = float(r["seconds"])
        y = 132 + i * 43
        width = secs * 400 / extent
        assert 0 < width <= 400
        c = green if i >= 2 else blue
        text(32, y, name, 20, ink, 550)
        parts.append(
            f'<rect x="243" y="{y - 17}" width="400" height="19" rx="4" fill="#e4ebe7"/>'
        )
        parts.append(
            f'<rect x="243" y="{y - 17}" width="{width:.2f}" height="19" rx="4" fill="{c}"/>'
        )
        text(740, y, f"{secs:.2f} s", 19, c, 650, "end")
        steps = float(counts[key]["steps"])
        assert steps.is_integer()
        text(842, y, f"{int(steps):,}", 20, ink, 450, "end")
        text(998, y, f"{float(r['tps']):.1f}", 20, ink, 550, "end")
    rule(290)
    text(
        32,
        324,
        caption,
        17,
        muted,
        450,
    )
    parts.append("</g></svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--copy", action="store_true")
    args = p.parse_args()
    out = args.out or Path(__file__).with_name("copy.svg" if args.copy else "edits.svg")
    out.write_text(copy_figure() if args.copy else figure())
