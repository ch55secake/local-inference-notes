"""Build the numerical tables for Note 6 from the isolated timing records."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "midrange"))
import results as r


def table(name, rows):
    body = "\n".join(" & ".join(str(x) for x in row) + r" \\" for row in rows)
    return "\\newcommand{\\" + name + "}{%\n" + body + "\n}\n"


def number(name, value):
    return "\\newcommand{\\" + name + "}{" + f"{value:,.2f}" + "}\n"


def policy(data, order):
    """Compare priorities on complete sessions, including restorations."""
    for arm, label in order:
        runs = list(r.summarize_main(arm, data[arm, "main"]))
        changes = data.get((arm, "edits"), [])[1:]
        switches = data[arm, "rotation"]
        files = r.by_size(data[arm, "source"], 65536)
        restores = [item for item in files if item["phase"] == "restore"]
        yield (
            label,
            f"{runs[-1]['fresh_ms'] / 1000:.2f}",
            f"{runs[-1]['edit_ms'] / 1000:.2f}",
            f"{r.total(changes):.2f}" if changes else r"\textemdash",
            f"{r.total(restores):.2f}",
            f"{r.total(files):.2f}",
            sum(s["reused"] > 0 for s in switches),
            f"{r.total(switches):.2f}",
        )


def terminal_rotations():
    visits = list(r.client_trials.observations(r.DATA, r.require))
    for run in r.client_trials.summary(r.DATA, visits, r.require):
        yield (
            run["option"].title(),
            f"{run['correct']}/9",
            f"{run['hits_on_return']}/6",
            *(
                f"{run[k]:.2f}"
                for k in (
                    "open_client_s",
                    "return_client_s",
                    "command_s",
                    "checks_s",
                    "with_checks_s",
                    "sampled_wh",
                )
            ),
        )


def terminal(data):
    for name, label in (("focus", "BF16"), ("focus8", "INT8")):
        log = r.DATA / name / "client.txt"
        raw = list(r.client_calls(log, name, data["aligned", "main"]))
        for n in r.SIZES:
            group = [x for x in raw if x["band"] == n]
            assert len(group) == 5 and group[0]["reused"] == 0
            assert all(row["token_ms"] == row["visible_ms"] for row in group)
            yield (
                label,
                f"{n:,}",
                f"{group[0]['token_ms'] / 1000:.3f}",
                group[1]["token_ms"],
                group[2]["token_ms"],
                f"{group[3]['token_ms'] / 1000:.3f}",
                group[4]["token_ms"],
            )


def rotations(data):
    arms = [
        ("edge", "Indexed"),
        ("edge8", "Indexed8"),
        ("history", "Partial"),
        ("resident", "Two paths"),
        ("trio", "Four slots"),
        ("replay", "ReplaySSM"),
    ]
    for arm, label in arms:
        if (arm, "rotation") not in data:
            continue
        rows = data[arm, "rotation"]
        r.matched(data["edge", "rotation"], rows)
        opening = [i for i in rows if i["kind"] == "willow"]
        other = [i for i in rows if i["kind"] != "willow"]
        edits = data.get((arm, "edits"), [])[1:]
        assert (
            len(opening) == 3
            and len(other) == 5
            and all(i["reused"] == 0 for i in opening)
        )
        yield (
            label,
            sum(x["reused"] > 0 for x in other),
            sum(x["correct"] for x in rows),
            f"{r.total(opening):.2f}",
            f"{r.total(other):.2f}",
            f"{r.total(rows):.2f}",
            f"{r.total(edits):.2f}" if edits else r"\textemdash",
        )


def switch_controls(data):
    if ("trio", "switches") not in data:
        return
    for row in r.switches_by_policy(data["trio", "switches"]):
        yield (
            row["scenario"].capitalize(),
            row["policy"].capitalize(),
            f"{row['hits']}/{row['returns']}",
            f"{row['correct']}/{row['returns'] + row['opens']}",
            f"{row['open_s']:.2f}",
            f"{row['return_s']:.2f}",
            f"{row['total_s']:.2f}",
        )


def board_rows(data):
    for item in r.board.summary(r.DATA, data, r.total, r.require):
        if item["sequence"] not in {"cycle", "mixed"}:
            continue
        yield (
            item["sequence"].capitalize(),
            item["policy"].capitalize(),
            f"{item['elapsed_s']:.1f}",
            f"{item['mean_w']:.1f}",
            f"{item['board_kj'] / 3.6:.2f}",
            f"{item['peak_gpu_c']:.1f}",
            int(item["peak_fan_pct"]),
        )


def project_rows(data):
    if ("anchors", "projects") not in data:
        return
    rows = data["anchors", "projects"]
    for key, label in (
        ("one", "One path"),
        ("two", "Two paths"),
        ("anchors", "Earlier states"),
    ):
        visits = [r for r in rows if r["policy"] == key]
        loads, edits, undos = [
            [x for x in visits if x["phase"] == v]
            for v in ("before", "edit", "restore")
        ]
        assert len(loads) == len(edits) == len(undos) == 3
        yield (
            label,
            f"{sum(x['reused'] > 0 for x in edits)}/3",
            f"{sum(x['reused'] > 0 for x in undos)}/3",
            f"{sum(x['correct'] for x in visits)}/9",
            *(f"{r.total(part):.2f}" for part in (loads, edits, undos, visits)),
        )


def placements(data, during=False):
    worker, suite, count, policies = (
        ("during", "keep", 2, r.shift_stats.DURING_POLICIES)
        if during
        else ("spread", "shift", 3, r.shift_stats.POLICIES)
    )
    chosen = [
        row
        for i in range(count)
        for row in data.get((f"{worker}{i}", f"{suite}{i}"), [])
    ]
    if not chosen:
        return
    labels = {"two": "Ends", "anchors": "Tail", "spread": "Spread", "during": "During"}
    for summary in r.shift_stats.summary("pooled", chosen, r.total, policies):
        n = summary["visits"]
        yield (
            labels[summary["policy"]],
            f"{summary['edit_hits']}/{n // 3}",
            f"{summary['follow_hits']}/{n // 3}",
            f"{summary['correct']}/{n}",
            f"{summary['open_s']:.2f}",
            f"{summary['edit_s']:.2f}",
            f"{summary['follow_s']:.2f}",
            f"{summary['all_s']:.2f}",
        )


def widths(data, arm):
    for item in r.choice_summary(data):
        if item["profile"] != arm or item["size"] != "pooled":
            continue
        editing = item["suite"] == "functions"
        yield (
            "Edits" if editing else "Writing",
            f"{item['temperature']:.1f}",
            item["drafts"],
            item["cases"],
            item["code"] if editing else r"\textemdash",
            f"{item['stream_tps']:.1f}",
            f"{item['total_s']:.2f}",
            item["same"],
            f"{item['same_s']:.2f}" if item["same"] else r"\textemdash",
        )


def output_rows(data):
    for item in r.output_summary(list(r.output_pairs(data))):
        if item["size"] != "pooled":
            continue
        yield (
            "A" if item["suite"] == "examples" else "B",
            {
                "whole": "Whole",
                "fragments": "Fragments",
                "estimated_retry": "Retry$^*$",
            }[item["mode"]],
            item["correct"],
            item["rejected"],
            item["wrong_emitted"],
            f"{item['output_tokens']:,}",
            f"{item['all_s']:.2f}",
            item["both_correct"],
            f"{item['both_s']:.2f}",
        )


def input_rows(data):
    for s in r.input_stats.compare(data, r.first, r.total):
        if s["task"] == "both" or s["size"] == "pooled" or s["profile"] != "followup":
            continue
        yield (
            f"{s['size'] // 1000}K",
            "Independent" if s["task"] == "single" else "Chat",
            round(s["whole_first_ms"]),
            round(s["cached_first_ms"]),
            f"{s['whole_total_s']:.2f}",
            f"{s['cached_total_s']:.2f}",
            s["faster"],
            s["same_reuse"],
        )


def combined_rows(data):
    labels = {
        "full": "Neither",
        "text": "Text",
        "attention": "Split",
        "both": "Both",
    }
    for s in r.input_stats.factors(data, r.first, r.total):
        if s["size"] != "pooled":
            continue
        yield (
            labels[s["mode"]],
            round(s["median_first_ms"]),
            round(s["median_prefill_ms"]),
            f"{s['sum_first_s']:.2f}",
            f"{s['all_s']:.2f}",
            s["correct"],
            s["same_text"],
            s["same_reuse"],
        )


def cache_rows():
    data = {(s["query"], s["launch"]): s for s in r.gpu_stats.launches(cache=True)}
    for q in (3, 4, 5, 7, 8, 9):
        suffix = f"-{16 if q < 5 else 32}-32-4-2-32"
        rows = [
            data[q, tag] for tag in ("present", "inline" + suffix, "planes" + suffix)
        ]
        yield (
            q,
            *(round(s[f"us_{n}"]) for n in (32768, 65536) for s in rows),
            f"{rows[1]['long_saved_pct']:.1f}",
        )


def writer_rows(data):
    labels = {
        "reference": "Original",
        "aligned": "Tuned",
        "followup": "Split",
        "int8": "INT8",
        "edge": "Indexed",
        "edge8": "Indexed8",
    }
    for x in r.writing_rates(data):
        if x["input"] == "all" and x["profile"] in labels:
            yield (
                labels[x["profile"]],
                f"{x['greedy_tps']:.1f}",
                f"{x['sampled_tps']:.1f}",
                f"{x['tps']:.1f}",
                f"{x['accepted']:.2f}",
                f"{x['tokens']:,}",
                x["stop"],
                f"{x['seconds']:.2f}",
            )


def ending_rows(data):
    for name, page, cache in (("edge", 576, "BF16"), ("edge8", 1152, "INT8")):
        if (name, "endings") not in data:
            continue
        table = list(r.endings(data[name, "endings"], page))
        for x in r.ending_groups(table):
            if x["set"] == "all":
                continue
            mode = {"page": "Page", "state": "State", "both": "Both"}[x["mode"]]
            yield (
                cache,
                "Target" if x["set"] == "targeted" else "Control",
                mode,
                x["files"],
                round(x["median_first_ms"]),
                round(x["median_second_ms"]),
                f"{x['next_s']:.2f}",
                f"{x['all_s']:.2f}",
                x["correct"],
            )


def code_rows(data):
    if ("followup", "practice") not in data:
        return
    stats = list(r.practice_summary(data))
    for n in (*r.SIZES, "all"):
        for s in stats:
            if s["size"] == n and s["profile"] in {"followup", "int8", "edge", "edge8"}:
                yield (
                    f"{n:,}" if n != "all" else "All",
                    {
                        "followup": "Split",
                        "int8": "INT8",
                        "edge": "Indexed",
                        "edge8": "Indexed8",
                    }[s["profile"]],
                    s["code"],
                    s["emitted_wrong"],
                    s["edits"] - s["emitted"],
                    f"{s['all_s']:.2f}",
                    f"{s['tps']:.1f}",
                    f"{s['first_ms']:.0f}",
                )


def copy_rows(data):
    pairs = list(r.copy_stats.observations(data, r.matched, r.first))
    for row in r.copy_stats.summary(pairs):
        if row["hit"] not in {"partial", "aligned"}:
            continue
        yield (
            "BF16" if row["profile"] == "copies" else "INT8",
            "Inside" if row["hit"] == "partial" else "At end",
            row["pairs"],
            *(
                f"{row[k]:.1f}"
                for k in (
                    "old_first_ms",
                    "new_first_ms",
                    "saved_first_ms",
                    "saved_prefill_ms",
                )
            ),
            row["faster_first"],
        )


def grid_rows():
    if not (r.DATA / "copies" / "plan.check").exists():
        return
    for row in r.copy_stats.plans(r.require):
        yield (
            "BF16" if row["profile"] == "copies" else "INT8",
            "Live" if row["layout"] == "observed" else "Control",
            f"{row['bytes'] / 2**20:.1f}",
            f"{row['old_blocks']:,}",
            f"{row['new_blocks']:,}",
            f"{row['old_ms']:.2f}",
            f"{row['new_ms']:.2f}",
        )


def within_rows(data):
    pairs = list(r.within_stats.pairs(data, r.first, r.require))
    for row in r.within_stats.summarize(pairs):
        if row["size"] != "all":
            continue
        yield (
            "BF16" if row["profile"] == "within" else "INT8",
            "Inside" if row["offset"] == "partial" else "At end",
            row["pairs"],
            *(
                f"{row[key]:.2f}"
                for key in (
                    "old_first_ms",
                    "new_first_ms",
                    "saved_first_ms",
                    "saved_prefill_ms",
                )
            ),
            row["wins_first"],
        )


def draft_rows(data):
    for arm, label, suite in (
        ("span", "BF16, six", "proposals"),
        ("backoff", "BF16, seven", "fallback"),
        ("hint7", "BF16, hint 7", "fallback"),
        ("span13", "BF16, thirteen", "fallback"),
        ("steady13", "BF16, two files", "fallback"),
        ("span8", "INT8, six", "proposals"),
        ("backoff8", "INT8, seven", "fallback"),
        ("byte13", "INT8, thirteen", "fallback"),
    ):
        if (arm, suite) not in data:
            continue
        rows = data[arm, suite]
        pairs = list(
            r.span_stats.compare(arm, rows, r.first, r.total, r.unfenced, r.emitted)
        )
        combined = list(r.span_stats.summary(arm, rows, pairs))[-1]
        yield (
            label,
            f"{combined['neural_seconds']:.2f}",
            f"{combined['source_seconds']:.2f}",
            f"{combined['saved_pct']:.1f}",
            f"[{combined['p025']:.1f}, {combined['p975']:.1f}]",
            combined["wins"],
            combined["same_reply"],
            f"{combined['neural_code']} / {combined['source_code']}",
        )


def switches_between_modes():
    folder = r.DATA / "focus-mixed/switch"
    if not (folder / "commands.jsonl").is_file():
        return
    commands = list(r.mixed_stats.read(folder))
    for pair in r.mixed_stats.pairs(commands):
        if pair["first_pair"]:
            yield (
                f"{pair['size']:,}",
                pair["role"].capitalize(),
                f"{pair['first_first_text_ms']:,}",
                f"{pair['second_first_text_ms']:,}",
                f"{pair['second_reused']:,}",
                f"{pair['first_command_s']:.2f}",
                f"{pair['second_command_s']:.2f}",
            )


def pool_times():
    folders = [r.DATA / arm / "switch" for arm in ("focus-mixed", "pool90")]
    if not all((f / "commands.jsonl").is_file() for f in folders):
        return
    rows = [list(r.mixed_stats.read(f)) for f in folders]
    pairs = list(r.mixed_stats.pool_comparison(*rows))
    for x in r.mixed_stats.pool_summary(pairs):
        if x["size"] == "all":
            continue
        yield (
            f"{x['size']:,}",
            f"{x['fraction']:.2f}",
            f"{x['open_s']:.2f}",
            x["reloads"],
            f"{x['returns_s']:.2f}",
            f"{x['all_commands_s']:.2f}",
            f"{x['slowest_return_ms']:,}",
        )


def typing_times():
    folder = r.DATA / "focus-ready"
    if not (folder / "typing.jsonl").is_file():
        return
    entries = list(r.preload_stats.commands(folder))
    matched = [p for p in r.preload_stats.pairs(entries) if p["turn"] == "first"]
    for pair in sorted(matched, key=lambda p: (p["size"], p["delay"])):
        yield (
            f"{pair['size']:,}",
            pair["delay"],
            f"{pair['plain_text_ms'] / 1000:.3f}",
            f"{pair['preload_text_ms'] / 1000:.3f}",
            f"{pair['plain_launch_text_s']:.3f}",
            f"{pair['preload_launch_text_s']:.3f}",
            f"{pair['preload_reused']:,}",
        )


def row_timings(data):
    if ("rows16", "rows") not in data:
        return
    pairs = list(r.rows_stats.pairs(data["rows16", "rows"]))
    for x in r.rows_stats.summary(pairs):
        if x["size"] != "all":
            yield (
                f"{x['size']:,}",
                x["kind"].capitalize(),
                f"{x['full_first_s']:.3f}",
                f"{x['tail_first_s']:.3f}",
                f"{x['median_paired_ms']:.1f}",
                x["faster"],
                x["same_reply"],
            )


def vocab_timings(data):
    if ("output8", "practice") not in data:
        return
    sections = {
        "prose-greedy": "Prose, greedy",
        "prose-sample": "Prose, sampled",
        "code-greedy": "Code, greedy",
        "code-sample": "Code, sampled",
        "edit": "Function edits",
    }
    for x in r.output_rows.comparisons(
        data, "edge8", "output8", r.matched, r.require, r.total, r.unfenced, r.streaming
    ):
        if x["group"] in sections:
            yield (
                sections[x["group"]],
                x["pairs"],
                f"{x['a_requests_s']:.2f}",
                f"{x['b_requests_s']:.2f}",
                x["same_reply"],
                x["matched"],
                f"{x['a_matched_s']:.2f}",
                f"{x['b_matched_s']:.2f}",
            )


def command_edits():
    folder = r.DATA / "focus-edit"
    if not (folder / "client.jsonl").is_file():
        return
    pairs = list(r.edit_stats.compare(list(r.edit_stats.read(folder))))
    for row in r.edit_stats.summary(pairs):
        size = row["size"]
        yield (
            "All" if size == "all" else f"{size // 1000}K",
            row["pairs"],
            f"{row['neural_command_s']:.2f}",
            f"{row['source_command_s']:.2f}",
            row["switched"],
            row["wins"],
            row["same_reply"],
            f"{row['neural_correct']} / {row['source_correct']}",
        )


def fast_commands():
    for name, width in r.edit_stats.FAST:
        folder = r.DATA / name
        if not (folder / "client.jsonl").exists():
            continue
        records = list(r.edit_stats.fast_read(folder, width))
        pairs = list(r.edit_stats.compare(records))
        s = list(r.edit_stats.summary(pairs))[-1]
        times = r.edit_stats.fast_timings(folder, records)
        yield (
            width,
            f"{s['neural_command_s']:.2f}",
            f"{s['source_command_s']:.2f}",
            f"{s['saved_pct']:.1f}",
            f"[{s['p025']:.1f}, {s['p975']:.1f}]",
            s["same_reply"],
            f"{s['neural_correct']} / {s['source_correct']}",
            f"{times['commands_and_checks_s']:.1f}",
        )


def attention_groups():
    root = r.DATA / "heads"
    if not (root / "heads.check").is_file():
        return
    rows = list(r.gpu_stats.grouped_heads(root))
    for start in range(0, len(rows), 3):
        reference, two, one = rows[start : start + 3]
        yield (
            f"{reference['limit']:,}",
            f"{reference['tokens']:,}",
            f"{reference['queries']:,}",
            *(f"{x['median_ms']:.2f}" for x in (reference, two, one)),
            *(f"{x['median_change_pct']:+.2f}" for x in (two, one)),
        )


def offset_rows(data):
    for record in r.offset_stats.summary(data, r.matched, r.first, r.total, r.require):
        if record["band"] != "all" or record["request"] not in (
            "open",
            "change",
            "follow",
        ):
            continue
        yield (
            record["unit"],
            {"open": "Open", "change": "Edit", "follow": "Follow-up"}[
                record["request"]
            ],
            record["requests"],
            record["more_reuse"],
            record["less_reuse"],
            f"{record['delta_tokens']:,}",
            f"{record['first_median_ms']:,.1f}",
            f"{record['total_s']:.2f}",
            record["correct"],
        )


def chat_rows(data):
    if ("turns", "turns") not in data:
        return
    pairs = list(r.turn_stats.pairs(data["turns", "turns"], r.first, r.total))
    for row in r.turn_stats.summary(pairs):
        n = row["size"]
        yield (
            "All" if n == "all" else f"{n // 1000}K",
            row["pairs"],
            row["same_history"],
            row["more_reuse"],
            f"{row['normal_computed']:,}",
            f"{row['retain_computed']:,}",
            f"{row['normal_first_ms']:.0f}",
            f"{row['retain_first_ms']:.0f}",
            f"{row['normal_correct']} / {row['retain_correct']}",
        )


def terminals_for_two():
    for stem, limit in (
        ("pair", "896"),
        ("long", "1,536"),
        ("large", "1,536*"),
        ("repeat", "1,536**"),
    ):
        if not all(
            (r.DATA / name / (stem + ".jsonl")).is_file()
            for name in r.pair_stats.NAMES[stem]
        ):
            continue
        recordings = [
            list(r.pair_stats.scan(r.DATA / name, i, stem))
            for i, name in enumerate(r.pair_stats.NAMES[stem])
        ]
        for item in r.pair_stats.summary(recordings[0] + recordings[1]):
            if item["block"] != "all":
                continue
            yield (
                limit,
                "Usual" if item["policy"] == "usual" else "Priority",
                item["requests"],
                item["reloads"],
                f"{item['warm_first_s']:.2f}",
                f"{item['total_s']:.2f}",
                f"{item['elapsed_s']:.2f}",
                f"{item['correct']}/{item['tickets']}",
            )


def priority_rows(data):
    for sample in r.root_stats.FILES:
        if ("roots", sample) not in data:
            continue
        audited = list(
            r.root_stats.read(r.DATA / "roots", sample, data["roots", sample])
        )
        items = list(r.root_stats.pairs(sample, audited, r.first, r.total))
        for row in sorted(r.root_stats.summary(items), key=lambda x: -x["first"]):
            yield (
                f"{row['size'] // 1000}K",
                "Usual" if row["policy"] == "usual" else "Priority",
                row["earlier_missing"],
                row["missing_attention"],
                row["missing_state"],
                row["write_misses"],
                f"{row['opens_s']:.2f}",
                f"{row['writes_s']:.2f}",
                f"{row['total_s']:.2f}",
                row["correct"],
            )


def history_rows(data):
    def line(section, task, x, column):
        accuracy = (
            "n/a"
            if task in ("Code", "Writing")
            else (f"{x['normal_correct']} / {x['retain_correct']}")
        )
        return (
            section,
            task,
            x["pairs"],
            x["same_reply"] if "same_reply" in x else x["same_answer"],
            f"{x['normal_first_ms']:.1f}",
            f"{x['retain_first_ms']:.1f}",
            f"{x['normal_' + column]:.2f}",
            f"{x['retain_' + column]:.2f}",
            accuracy,
        )

    if ("dialogue", "dialogue") in data:
        rows = list(
            r.dialogue_trial.pairs(data["dialogue", "dialogue"], r.first, r.total)
        )
        for x in r.dialogue_trial.summary(rows):
            task = {"code": "Code", "name": "Function", "argument": "Parameter"}[
                x["kind"]
            ]
            yield line("65K", task, x, "command_s")
    if (r.DATA / "dialogue/history.jsonl").is_file():
        turns = list(
            r.history_stats.compare(list(r.history_stats.read(r.DATA / "dialogue")))
        )
        for x in r.history_stats.summary(turns):
            if x["kind"] in ("write", "ticket"):
                yield line(
                    "49K",
                    "Writing" if x["kind"] == "write" else "Ticket",
                    x,
                    "client_s",
                )


def edit_sessions():
    sessions = r.edit_stats.session_rows(r.DATA)
    if len(sessions) != 4:
        return
    for t in r.edit_stats.session_summary(sessions):
        yield (
            str(t["block"] + 1),
            "MTP" if t["mode"] == "neural" else "Source",
            *(
                f"{t[key]:.2f}"
                for key in ("opens_s", "edits_s", "checks_s", "elapsed_s", "board_wh")
            ),
            t["correct"],
        )


def make():
    data = r.read_all()
    old, new = "reference", "aligned"
    first = {
        (arm, row["tokens"]): row
        for arm in [old, "dense", new]
        for row in r.summarize_main(arm, data[arm, "main"])
    }
    out = "% Generated by paper/revisions.py from midrange/data\n"
    boots = list(r.gpu_stats.startup())
    out += "\\newcommand{\\TrialStarts}{" + str(len(boots)) + "}\n"
    for index, name in [(1, "APITime"), (2, "WarmTime")]:
        times = [float(record[index]) for record in boots]
        out += number(name + "Min", min(times))
        out += number(name + "Max", max(times))
    out += number("LateWait", first[new, 65536]["edit_ms"] / 1000)
    out += number("OldTotal", r.total(data[old, "main"]))
    out += number("NewTotal", r.total(data[new, "main"]))
    reads, rates = [], []
    for n in r.SIZES:
        a, d, b = [first[arm, n] for arm in (old, "dense", new)]
        reads.append(
            (
                f"{n:,}",
                *(f"{s['edit_ms'] / 1000:.2f}" for s in (a, d, b)),
                *(f"{s['fresh_ms'] / 1000:.2f}" for s in (a, b)),
                f"{b['edit_reused']:,}",
            )
        )
        rates.append(
            (
                f"{n:,}",
                *(f"{s['writing_tps']:.1f}" for s in (a, b)),
                *(f"{s['copy_tps']:.1f}" for s in (a, b)),
                *(f"{s['follow_ms']:.0f}" for s in (a, b)),
            )
        )
    out += table("FirstRows", reads)
    out += table("SpeedRows", rates)
    before, after = (data[arm, "edits"][1:] for arm in ("seven", new))
    r.matched(before, after)
    out += table(
        "RevisionRows",
        (
            (
                i,
                f"{a['prefix']:,}",
                f"{a['reused']:,}",
                f"{b['reused']:,}",
                f"{r.first(a) / 1000:.2f}",
                f"{r.first(b) / 1000:.2f}",
            )
            for i, (a, b) in enumerate(zip(before, after, strict=True), 1)
        ),
    )
    out += number("EarlierTotal", r.total(before))
    out += number("RefreshTotal", r.total(after))
    out += table(
        "WidthRows",
        (
            (
                x["drafts"],
                f"{x['writing_tps']:.1f}",
                f"{x['accepted_per_step']:.2f}",
                f"{x['copy_tps']:.1f}",
                f"{x['minimum_reused']:,}",
            )
            for x in r.summarize_widths(new, data[new, "widths"])
        ),
    )
    source = list(r.compare_files(data[old, "source"], data[new, "source"]))
    out += table(
        "SourceRows",
        (
            (
                f"{s['input']:,}",
                s["position"].capitalize(),
                f"{s['prefix']:,}",
                f"{s['original_reused']:,}",
                f"{s['focus_reused']:,}",
                f"{s['original_ms'] / 1000:.2f}",
                f"{s['focus_ms'] / 1000:.2f}",
            )
            for s in source
            if s["phase"] == "edit"
        ),
    )
    out += table(
        "PatchRows",
        (
            (
                "Original" if item["profile"] == old else "Tuned",
                item["drafts"],
                item["first_name_matches"],
                item["passed"],
                item["pass_without_fence"],
                item["capped"],
                f"{item['all_s']:.2f}",
            )
            for item in sorted(
                r.patch_summary(data),
                key=lambda k: (k["profile"] != old, k["drafts"]),
            )
        ),
    )
    out += table(
        "ConfirmRows",
        (
            (
                f"{s['tokens']:,}" if s["tokens"] != "all" else "Pooled",
                f"{s['temperature']:.1f}",
                f"{s['original_tps']:.1f}",
                f"{s['focus_tps']:.1f}",
                f"{s['faster_streams']}/{s['pairs']}",
                f"{s['same_text']}/{s['pairs']}",
                f"{s['original_s']:.1f}",
                f"{s['focus_s']:.1f}",
            )
            for s in r.confirm_summary(data[old, "confirm"], data[new, "confirm"])
        ),
    )
    edits = list(r.edit_summary(list(r.boundary_pairs(data))))
    out += table(
        "LayoutRows",
        (
            (
                "Pilot set" if item["pack"] == "initial" else "Additional",
                f"{item['size']:,}",
                item["one_name"],
                item["two_name"],
                item["one_raw"],
                item["two_raw"],
                item["one_code"],
                item["two_code"],
            )
            for item in edits
        ),
    )
    original, focus = [data[arm, "rotation"] for arm in (old, new)]
    r.matched(original, focus)
    out += table(
        "RotationRows",
        (
            (
                i,
                a["document"],
                a["kind"].capitalize(),
                f"{a['reused']:,}",
                f"{b['reused']:,}",
                f"{r.first(a) / 1000:.2f}",
                f"{r.first(b) / 1000:.2f}",
            )
            for i, (a, b) in enumerate(zip(original, focus, strict=True), 1)
        ),
    )
    order = [
        ("reference", "Original"),
        ("aligned", "Tuned"),
        ("packed", "FIFO"),
        ("recent", "Recent"),
        ("memo", "Memo"),
        ("followup", "Split"),
        ("int8", "INT8"),
        ("copies", "Copy"),
        ("copies8", "Copy8"),
        ("edge", "Indexed"),
        ("edge8", "Indexed8"),
    ]
    tested = [(tag, label) for tag, label in order if (tag, "source") in data]
    out += table("CacheRows", policy(data, tested))
    out += table("ReturnRows", rotations(data))
    out += table("SwitchRows", switch_controls(data))
    out += table("BoardRows", board_rows(data))
    out += table("ProjectRows", project_rows(data))
    out += table("PlacementRows", placements(data))
    out += table("DuringRows", placements(data, True))
    out += table("TerminalRows", terminal(data))
    out += table("TerminalRotationRows", terminal_rotations())
    out += table("ChoiceRows", widths(data, "recent"))
    out += table("OutputRows", output_rows(data))
    out += table("DraftRows", draft_rows(data))
    if transitions := list(switches_between_modes()):
        out += table("ModeSwitchRows", transitions)
    if pools := list(pool_times()):
        out += table("PoolTimes", pools)
    if typing := list(typing_times()):
        out += table("TypingTimes", typing)
    if rows := list(row_timings(data)):
        out += table("SuffixRows", rows)
    if vocab := list(vocab_timings(data)):
        out += table("VocabularyTimingRows", vocab)
    out += table("CommandEditRows", command_edits())
    if commands := list(fast_commands()):
        out += table("FastCommandRows", commands)
    out += table("EditSessionRows", edit_sessions())
    out += table("ChatRows", chat_rows(data))
    out += table("HistoryRows", history_rows(data))
    out += table("FilePriorityRows", priority_rows(data))
    out += table("TwoFileRows", terminals_for_two())
    if groups := list(attention_groups()):
        out += table("HeadRows", groups)
    if offsets := list(offset_rows(data)):
        out += table("OffsetRows", offsets)
    out += table("InputRows", input_rows(data))
    out += table(
        "CombinedRows", combined_rows(data) if ("followup", "inputs") in data else []
    )
    out += table("ByteRows", cache_rows())
    out += table("PrecisionCodeRows", code_rows(data))
    out += table(
        "WriterRows", writer_rows(data) if ("followup", "confirm") in data else []
    )
    out += table("EndRows", ending_rows(data) if ("edge", "endings") in data else [])
    out += table("CopyRows", copy_rows(data))
    out += table("GridRows", grid_rows())
    out += table("WithinRows", within_rows(data))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "revisions.tex")
    p.parse_args().out.write_text(make())
