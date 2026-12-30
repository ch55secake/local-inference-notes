"""Draw the command and open-client comparison using launch-to-text medians."""

import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render(rows):
    ink, muted, grid, background = "#152e34", "#4e6568", "#d2dfda", "#f7f8f5"
    order = ["python", "go", "python-open", "go-open"]
    names = ["Python command", "Go command", "Python, kept open", "Go, kept open"]
    items = {r["client"]: r for r in rows}
    assert set(order) == items.keys()
    n = int(items[order[0]]["prompts"])
    assert n == 28 and all(int(r["prompts"]) == n for r in items.values())
    assert all(
        0 < float(r["visible_ms"]) <= float(r["p95_ms"]) < 100 for r in items.values()
    )
    body = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title description" viewBox="0 0 1110 437">',
        '<title id="title">Time to first visible character across four ways to call the same model</title>',
        '<desc id="description">'
        + escape(
            ". ".join(
                f"{name} took {float(items[key]['visible_ms']):.1f} milliseconds at the median"
                for name, key in zip(names, order, strict=True)
            )
        )
        + ".</desc>",
        f'<rect width="1110" height="437" rx="13" fill="{background}"/>',
        '<g font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
    ]

    def label(x, y, msg, size=18, color=ink, weight=450, anchor="start"):
        body.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(msg)}</text>'
        )

    def line(x1, y1, x2, y2, c=grid, width=1):
        body.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{width}"/>'
        )

    def axis(ms):
        return round(277 + 5.2 * ms, 2)

    label(38, 51, "How long until the first word?", 30, ink, 670)
    label(38, 83, "28 messages  /  Qwen3.5-4B  /  one active request", 18, muted)
    label(1070, 53, "RTX 3060    ·    vLLM", 17, muted, 600, "end")
    label(38, 137, "Client", 16, muted, 600)
    for x in range(0, 101, 20):
        label(
            axis(x), 137, str(x) + (" ms" if x == 100 else ""), 15, muted, 450, "middle"
        )
        line(axis(x), 152, axis(x), 355)
    label(921, 137, "Median", 16, muted, 600, "end")
    label(1070, 137, "95th pct.", 16, muted, 600, "end")
    line(38, 253, 1070, 253)
    for (name, key), y in zip(
        zip(names, order, strict=True), [177, 226, 283, 332], strict=True
    ):
        row = items[key]
        center, tail = (float(row[k]) for k in ("visible_ms", "p95_ms"))
        color = "#116b60" if key.startswith("go") else "#425478"
        label(38, y + 7, name, 20, ink, 560)
        line(axis(center), y, axis(tail), y, color, 2)
        line(axis(tail), y - 9, axis(tail), y + 9, color, 2)
        body.append(
            f'<rect x="277" y="{y - 10}" width="{axis(center) - 277:.2f}" height="20" rx="3" fill="{color}"/>'
        )
        label(921, y + 7, f"{center:.1f} ms", 20, color, 670, "end")
        label(1070, y + 7, f"{tail:.1f} ms", 19, muted, 500, "end")
    line(38, 371, 1070, 371)
    label(
        38,
        408,
        "The clock starts at command launch or when a line enters an open client. The model is already loaded.",
        18,
        muted,
    )
    return "\n".join(body + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", type=Path, default=HERE / "open_summary.csv")
    p.add_argument("--out", type=Path, default=HERE / "latency.svg")
    args = p.parse_args()
    with args.table.open() as f:
        args.out.write_text(render(csv.DictReader(f)))
