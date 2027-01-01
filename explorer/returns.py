"""Draw the chat replay from the measured first-text and completion clocks."""

import argparse
import csv
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETTINGS = {
    "fixedbase": "File ≤ 68,608",
    "fixedfile": "File ≤ 73,728",
    "fixedturn": "Question ≤ 73,728",
}


def draw():
    with (HERE.parent / "midrange/tables/growing-chats/fixed_summary.csv").open() as f:
        runs = {r["profile"]: r for r in csv.DictReader(f) if r["section"] == "returns"}
    if runs.keys() != SETTINGS.keys():
        raise ValueError("Expected the three policies in the fixed replay")
    times = []
    for profile in SETTINGS:
        item = runs[profile]
        a, b, total = (
            float(item[key]) for key in ("first_s", "after_first_s", "client_s")
        )
        if (
            item["turns"] != "32"
            or not (0 < a < total and 0 < b < total)
            or abs(total - a - b) > 0.001
        ):
            raise ValueError(profile)
        times.append((a, b, total))
    scale = 482 / max(t for _, _, t in times)
    gain = 100 * (1 - times[-1][2] / times[0][2])
    wait, write = "#c6522e", "#14645a"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="344" viewBox="0 0 900 344" role="img" aria-labelledby="title detail">',
        '<title id="title">Time to finish 32 replies across two long chats</title>',
        f'<desc id="detail">Client time fell from {times[0][2]:.2f} to {times[-1][2]:.2f} seconds. Waiting for first text fell from {times[0][0]:.2f} to {times[-1][0]:.2f} seconds. The remaining time barely changed.</desc>',
        '<rect width="900" height="344" fill="#f6f6f0" rx="12"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#182f31">',
    ]

    def label(x, y, value, size=17, color="#182f31", anchor="start", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    label(30, 39, "Where the time went", 26, weight=700)
    label(
        30,
        66,
        "32 returns to two 65K chats  ·  Priority by input token limit",
        17,
        "#476061",
    )
    label(868, 43, f"{gain:.0f}% less time", 27, write, "end", 700)
    for x, color, legend in [
        (30, wait, "Waiting for first text"),
        (265, write, "Finishing the reply"),
    ]:
        parts.append(
            f'<rect x="{x}" y="91" width="14" height="14" rx="2" fill="{color}"/>'
        )
        label(x + 23, 104, legend, 16)
    label(868, 104, "Total time", 15, "#476061", "end", 700)
    parts.append('<path d="M30 119H870 M30 290H870" fill="none" stroke="#c6d2cc"/>')
    for i, (name, (a, b, total)) in enumerate(
        zip(SETTINGS.values(), times, strict=True)
    ):
        y = 138 + 51 * i
        label(30, y + 22, name, 18, weight=600)
        for x, t, color in [(223, a, wait), (223 + a * scale, b, write)]:
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{t * scale:.2f}" height="32" fill="{color}"/>'
            )
        label(868, y + 23, f"{total:.2f} s", 21, anchor="end", weight=700)
    label(
        30,
        322,
        f"Waits fell from {times[0][0]:.2f} s to {times[-1][0]:.2f} s. Time after first text stayed near {times[-1][1]:.0f} s.",
        17,
        "#314f4f",
    )
    parts.extend(("</g>", "</svg>"))
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "returns.svg")
    cli.parse_args().out.write_text(draw())
