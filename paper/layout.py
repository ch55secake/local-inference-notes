"""Reconstruct the tables in the Python project layout paper."""

import argparse
import json
from pathlib import Path

from revisions import HERE, r, table


def arrange_times():
    folder = r.DATA / "arrange/order"
    rows = list(r.arrange_stats.commands(folder))
    pairs = list(r.arrange_stats.pairs(rows))
    sections = {
        (s["size"], s["method"], s["subset"]): s for s in r.arrange_stats.summary(pairs)
    }
    for n in r.SIZES:
        for method in ("original", "tail"):
            overall = sections[n, method, "all"]
            yield (
                f"{n:,}",
                "Original" if method == "original" else "Moved",
                *(
                    f"{sections[n, method, k]['command_s']:.2f}"
                    for k in ("first", "planned", "other", "repeat", "all")
                ),
                overall["correct"],
            )


def recheck_times():
    folders = {n: r.DATA / "recheck" / f"n{n}" for n in r.SIZES}
    pairs = []
    for n, d in folders.items():
        pairs.extend(
            r.mixed_stats.recheck_pairs(list(r.mixed_stats.repeats(d, size=n)))
        )
    for x in r.mixed_stats.recheck_summary(pairs):
        if x["size"] == "all" or x["subset"] != "all":
            continue
        yield (
            f"{x['size']:,}",
            {"cold": "Fresh", "normal": "Usual", "aligned": "Chunk"}[x["mode"]],
            x["questions"],
            x["correct"],
            x["agrees_with_cold"] if x["mode"] != "cold" else r"\textemdash",
            f"{x['median_reused']:,.0f}",
            f"{x['median_first_ms']:,.1f}",
        )


def declaration_rows():
    folder = r.DATA / "signature/listing"
    data = r.declaration_stats
    commands = list(data.commands(folder))
    pairs = list(data.pairs(commands))
    methods = {"none": "Plain", "front": "Front", "end": "End"}
    cells = list(data.summary(commands, pairs))
    for s in cells:
        n = s["size"]
        if n == "all" or s["subset"] != "all":
            continue
        fresh = next(
            x
            for x in cells
            if x["size"] == n
            and x["subset"] == "new"
            and x["position"] == s["position"]
        )
        yield (
            f"{n:,}",
            methods[s["position"]],
            f"{s['median_added']:,.0f}",
            s["correct"],
            fresh["correct"],
            f"{s['median_first_ms']:,.1f}",
            f"{s['opening_s']:.2f}",
            f"{s['command_s']:.2f}",
            f"{s['elapsed_commands_s']:.2f}",
        )


def body_rows():
    folder = r.DATA / "signature/body"
    study = r.declaration_stats
    commands = list(study.body_commands(folder))
    pairs = list(study.pairs(commands, body=True))
    stats = {
        (s["size"], s["position"]): s
        for s in study.summary(commands, pairs, body=True)
        if s["subset"] == "all"
    }
    for size in (*r.SIZES, "all"):
        plain, end = stats[size, "none"], stats[size, "end"]
        yield (
            "Total" if size == "all" else f"{size:,}",
            end["questions"],
            plain["correct"],
            end["correct"],
            end["gained"],
            end["lost"],
            f"{plain['elapsed_commands_s']:.2f}",
            f"{end['elapsed_commands_s']:.2f}",
        )


def locate_rows():
    folder = r.DATA / "signature/locate"
    study = r.declaration_stats
    rows = list(study.locate_commands(folder))
    pairs = list(study.locate_pairs(rows))
    names = {"original": "Initial", "short": "Brief", "excerpt": "Brief + code"}
    for s in study.locate_summary(rows, pairs):
        n = s["size"]
        yield (
            "All" if n == "all" else f"{n:,}",
            names[s["mode"]],
            s["questions"],
            s["correct"],
            s["limit_reached"],
            s["generated"],
            f"{s['median_added']:.0f}",
            f"{s['median_first_ms']:.1f}",
            f"{s['command_s']:.2f}",
        )


def moving_changes():
    folder = r.DATA / "arrange/order"
    pairs = list(r.arrange_stats.pairs(list(r.arrange_stats.commands(folder))))
    for p in pairs:
        if p["size"] != 65536 or p["phase"] != "edit":
            continue
        yield (
            r"\texttt{" + Path(p["path"]).name + "}",
            "Yes" if p["active"] else "No",
            *(
                f"{p[k + '_first_change'] / p['characters'] * 100:.1f}"
                for k in ("original", "tail")
            ),
            *(f"{p[k + '_reused']:,}" for k in ("original", "tail")),
            *(f"{p[k + '_first_text_ms'] / 1000:.2f}" for k in ("original", "tail")),
        )


def joined_changes():
    folder = r.DATA / "joined/order"
    rows = list(r.arrange_stats.joined_commands(folder))
    pairs = list(r.arrange_stats.pairs(rows, joined=True))
    sections = {
        (s["size"], s["method"], s["subset"]): s
        for s in r.arrange_stats.summary(pairs, joined=True)
    }
    for size in r.SIZES:
        for method in ("tail", "indexed"):
            all_rows = sections[size, method, "all"]
            yield (
                f"{size:,}",
                "Yes" if method == "indexed" else "No",
                *(
                    f"{sections[size, method, k]['command_s']:.2f}"
                    for k in ("first", "planned", "other", "all")
                ),
                all_rows["correct"],
            )


def overhead():
    logs = r.DATA / "signature/packing.jsonl"
    cells = list(r.declaration_stats.pack_times(logs))
    values = list(map(json.loads, logs.read_text().splitlines()))
    names = {
        "plain": "Original",
        "active": "Moved",
        "front": "Front index",
        "end": "End index",
        "both": "Moved + end",
    }
    for cell in cells:
        times = [
            1000 * e["elapsed"]
            for e in values
            if (e["size"], e["mode"]) == (cell["size"], cell["method"])
        ]
        yield (
            f"{cell['size']:,}" if cell["method"] == "plain" else "",
            names[cell["method"]],
            *(f"{ms:.2f}" for ms in times),
            f"{cell['median_ms']:.2f}",
        )


def make():
    result = "% Generated by paper/layout.py from midrange/data\n"
    for label, source in (
        ("RecheckTimes", recheck_times),
        ("DeclarationRows", declaration_rows),
        ("BodyRows", body_rows),
        ("LocateRows", locate_rows),
        ("OrderTimes", arrange_times),
        ("LocationRows", moving_changes),
        ("JoinedRows", joined_changes),
        ("PreparationRows", overhead),
    ):
        data = list(source())
        if not data:
            raise ValueError(f"No table rows for {label}")
        result += table(label, data)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "layout.tex")
    p.parse_args().out.write_text(make())
