"""Export the committed research and the weight-free Linux clients to a new folder."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from stat import S_ISLNK
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "local-inference-notes"
GUIDE = """Local Inference Notes
{revision}

Open index.html to explore the results and nine papers offline.

Start with laststep.zip for chat, files and edits on a prepared Linux GPU
host. Extract it under ~/qwen35 and read laststep/README.md. Use focus8.zip
only to try an INT8 attention cache on file questions. It has a different
feature set and can change the answers. You need one server at a time.
For a fresh installation see README.md in {prefix}.zip.

Offline experiments
Open focus.html to compare retrieval and edits at 32K, 49K and 65K.
See index.html#typing for time to first text and index.html#switching
for two files. For Note 8, inspect edits at index.html#ordering and
individual Python answers at index.html#declarations.
For Note 9, open index.html#growing. Use “See the two-token miss” to
inspect the changed reply. Select the fixed conversation and compare
the wait for first text with the time remaining after text appeared.
The 16 new returns below that chart use deliberately chosen lengths.
Open index.html#later-turns to see six additional switches on the original
conversations. Toggle between first text and reused tokens. For the measured
91% experiment, see the README inside return91.zip. The separate
turn91.zip client also asks for extra checkpoints.
For an optional chat experiment, see focus.html#chat. Put ask_history.py
in the extracted focus/ directory and pass --chat --retain-header. This
keeps the fixed empty Qwen assistant header and can change later answers.
Select "Source drafts" or open focus.html#drafts to compare Python edits.
Open focus.html#function-start to inspect the answers in Note 7 and
focus.html#one-token for the first token of all 24 new functions.
The first read of an attachment can still take tens of seconds.
Extract {prefix}.zip and open README.md for the full collection.
The plots, answers, timing traces, and papers work offline. The separate
PDF files here are copies for quick reading. To check the complete archive,
run python3 -SB scripts/verify.py from the extracted folder with Python 3.11+
and Bash. A Git installation also enables historical source checks.

copy-repro.zip isolates the vLLM page copy without a model. Run it on a
CUDA host with vLLM 0.36.0 and an idle GPU.

Reproducing the papers

The remaining clients reproduce specific tests. The full list of commands
and the exporter's previous default are in midrange/VARIANTS.md inside
{prefix}.zip. The optional tools assume a prepared Linux GPU host.
Read their README files. Extract into a new directory, never on top of a
running installation. No model, engine, virtual environment or endpoint
is included. Local replay on the laptop requires none of those.

qwen35.zip             Scripts for the measured HTTP service and chat client
focus.zip              Tuned for 32K to 65K documents and file updates
ask_history.py         Optional chat client to place beside Focus's ask9.py
focus-pair.zip         Optional BF16 worker for two alternating file chats
focus-edit.zip         Optional prompt lookup with a neural fallback for edits
focus-name.zip         Optional function-name continuations for the edit client
focus-fast.zip         Two active file paths and a choice of 7 or 13 source proposals
focus-ready.zip        Adds optional --preload for reading a file while you type
prior90.zip            Two long chats with priority before the Qwen marker
                       Use ~/qwen35/prior90 for the 90% memory setting
return91.zip           Two growing chats on a dedicated 12 GiB card
                       Use ~/qwen35/return91 for the smaller buffer and 91% setting
turn91.zip             Experimental early checkpoint requests at the same setting
                       Use ~/qwen35/turn91 for the additional write hint
pool90.zip             Same client as Focus Ready with a larger cache for two 65K inputs
                       Use ~/qwen35/pool90 instead of ~/qwen35/focus-ready
pack_context.py        Build a text attachment from a fixed list of files
ORDER.md               Examples and limits for changing Python projects
projects.zip           Experimental four-draft BF16 client for three files
projects-during.zip    Optional version with checkpoints during file reads
long.zip               Original 131,072-token service with a BF16 cache
extended.zip           Experimental 262,144-token service with an INT8 cache
prompt-english.zip     Separate single-user terminal using the English list
prompt-output.zip      Same experiment with the output-ranked list
{editor}

All results describe one 12 GiB RTX 3060. Model answers can be wrong.
Verify outer file hashes with shasum -a 256 -c SHA256SUMS in this folder.

Author  ch55secake
Research assistance  Codex
"""


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def safe_archive(path, revision):
    names = git("ls-tree", "-r", "--name-only", "-z", revision).decode().split("\0")
    with ZipFile(path) as archive:
        files = [e for e in archive.infolist() if not e.is_dir()]
        if sorted(e.filename for e in files) != sorted(
            PREFIX + "/" + n for n in names if n
        ):
            raise ValueError("Git and ZIP inventories differ")
        for e in archive.infolist():
            q = Path(e.filename)
            if (
                not q.parts
                or q.parts[0] != PREFIX
                or ".." in q.parts
                or "\\" in e.filename
                or S_ISLNK(e.external_attr >> 16)
                or e.file_size > 40 * 2**20
            ):
                raise ValueError(f"Unexpected archive entry {e.filename}")
        if archive.testzip() is not None:
            raise ValueError("Archive read failed")
    return len(files)


def export_repro(tree, path):
    """Export the standalone synthetic replay without prompts or model data."""
    names = [
        "page_copy.py",
        "copy_trial.py",
        "data/copies/first.json",
        "data/copies8/first.json",
    ]
    files = {name: (tree / "midrange" / name).read_bytes() for name in names}
    files["copy_plan.csv"] = (
        tree / "midrange/tables/page-copy/copy_plan.csv"
    ).read_bytes()
    files["README.md"] = b"""# Copy-on-write on a dense KV page

Use vLLM 0.36.0 on an idle CUDA GPU. Reproduced on a 12 GiB RTX 3060.
The two captured layouts contain only dimensions, strides and counts.
The script creates new random data. No model or private endpoint is needed.

Run from this directory in the Python environment used by vLLM.

```bash
python -B copy_trial.py data/copies/first.json data/copies8/first.json
```

The script prints 15 JSON measurements for each of four conditions after
checking byte equality against independent view assignments, including
padding and unused pages. Each trial times both planners with the same
CUDA copy kernel. Original uses the installed planner. Ordered groups
dense pages in physical order. Control presents both paths with the axes
already ordered. Timing includes host work and a GPU synchronization.
See copy_plan.csv for the measurements in Local Inference Notes, paper 6.

Author ch55secake. Research assistance by Codex.
"""
    with ZipFile(path, "x") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo("copy-repro/" + name, (2026, 12, 31, 0, 0, 0))
            info.external_attr = 0o100600 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as archive:
        if archive.testzip() is not None or any(
            archive.read("copy-repro/" + name) != data for name, data in files.items()
        ):
            raise ValueError("Copy reproduction archive differs from source")


def overview(tree, revision):
    """Read the verified requests and command logs from Notes 6 to 9."""

    tables = tree / "midrange/tables"

    def read(name):
        with (tables / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    clients = read("overview/client")
    sessions = read("source-drafts/edit_sessions")
    projects = {r["option"]: r for r in read("file-rotation/terminal_project_summary")}
    if len(clients) != 30 or len(sessions) != 4 or set(projects) != {"ends", "tail"}:
        raise ValueError("Incomplete terminal comparison")

    def sums(mode, field):
        return sum(float(r[field]) for r in sessions if r["mode"] == mode)

    chat = next(r for r in read("file-chats/chat_summary") if r["size"] == "all")
    edits = next(
        r
        for r in read("completions/opening_summary")
        if r["size"] == "all" and r["panel"] == "fast"
    )
    history = read("file-chats/file_chat_summary")
    clocks = [r for r in read("hardware/elapsed") if r["launch"] == "roots"]

    def priority_times(sample):
        result = []
        for mode in ("usual", "priority"):
            (row,) = [
                x for x in history if x["sample"] == sample and x["policy"] == mode
            ]
            (clock,) = [
                x for x in clocks if x["suite"] == sample and x["policy"] == mode
            ]
            if (
                int(clock["requests"]) != 34
                or int(row["correct"]) != 16
                or abs(float(clock["requests_s"]) - float(row["total_s"])) > 0.001
            ):
                raise ValueError("Invalid two-file comparison")
            result.append(
                [
                    float(row["writes_s"]) + float(row["follow_s"]),
                    float(clock["elapsed_s"]),
                ]
            )
        return result

    def terminal_pair(stem, misses):
        rows = read(f"file-chats/{stem}_summary")
        if [(r["policy"], int(r["reloads"])) for r in rows] != [
            ("usual", misses),
            ("priority", 0),
        ] or not all(
            int(r["requests"]) == 34
            and int(r["opens"]) == 2
            and int(r["correct"]) == int(r["tickets"]) == 18
            for r in rows
        ):
            raise ValueError(f"Incomplete comparison of two terminals in {stem}")
        return [[float(row["warm_s"]), float(row["elapsed_s"])] for row in rows]

    drafts = {}
    for r in read("source-drafts/proposal_summary"):
        if r["profile"] not in {"backoff", "hint7", "span13", "steady13"}:
            continue
        item = {
            k: float(r[k])
            for k in (
                "pairs",
                "same_reply",
                "neural_seconds",
                "source_seconds",
                "neural_reloads",
                "source_reloads",
                "neural_code",
                "source_code",
            )
        }
        if item["pairs"] != (72 if r["size"] == "all" else 24):
            raise ValueError("Incomplete warm edit trial")
        drafts.setdefault(r["size"], {})[r["profile"]] = item
    if set(drafts) != {"32768", "49152", "65536", "all"} or any(
        len(items) != 4 for items in drafts.values()
    ):
        raise ValueError("Incomplete draft comparison")
    commands = {}
    for row in read("source-drafts/fast_terminal_summary"):
        band, width = row["size"], row["width"]
        if row["profile"] != {"7": "fast7", "13": "focus-fast"}[width]:
            raise ValueError("Unexpected terminal comparison")
        observation = {
            k: float(row[k])
            for k in (
                "pairs",
                "same_reply",
                "same_reuse",
                "wins",
                "neural_command_s",
                "source_command_s",
                "neural_first_ms",
                "source_first_ms",
                "neural_load_s",
                "source_load_s",
                "neural_correct",
                "source_correct",
            )
        }
        if observation["pairs"] != (
            36 if band == "all" else 12
        ) or width in commands.get(band, {}):
            raise ValueError("Incomplete terminal comparison")
        commands.setdefault(band, {})[width] = observation
    if set(commands) != set(drafts) or any(
        set(c) != {"7", "13"} for c in commands.values()
    ):
        raise ValueError("Missing terminal width")
    typing = {}
    for r in read("overview/typing_pairs"):
        if r["turn"] != "first":
            continue
        group = typing.setdefault(r["size"], {})
        if r["delay"] in group or r["read"] not in ("skipped", "completed", "failed"):
            raise ValueError("Unexpected first question")
        group[r["delay"]] = {
            "status": r["read"],
            "preload_s": float(r["preload_s"]),
            "reused": int(r["preload_reused"]),
            "size": int(r["preload_input"]),
            "exact": int(r["preload_exact"]) + int(r["plain_exact"]),
            "elapsed": [float(r[k + "_launch_text_s"]) for k in ("plain", "preload")],
            "wait": [int(r[k + "_text_ms"]) for k in ("plain", "preload")],
        }
    if set(typing) != {"32768", "49152", "65536"} or any(
        set(x) != {"0", "10", "38"} for x in typing.values()
    ):
        raise ValueError("Incomplete file preload timings")
    pools = {r["profile"]: r for r in read("hardware/capacity")}
    rotations = {k: [] for k in (*typing, "rotated")}
    different = read("project-switching/rotated_commands")
    if len(different) != 32:
        raise ValueError("Missing second-layout commands")
    different.extend(
        {"profile": "laststep", **row}
        for row in read("project-switching/final_rotated_commands")
    )
    for index, (filename, worker, after) in enumerate(
        (
            ("mixed_commands", "focus-mixed", "pool88"),
            ("pool_commands", "pool90", "pool90"),
            ("laststep_commands", "laststep", "laststep"),
        )
    ):
        records = read(f"project-switching/{filename}")
        if len(records) != 48:
            raise ValueError("Check the mixed command captures")
        for size, settings in rotations.items():
            if size == "rotated":
                stats = pools[after]
                group = [r for r in different if r["profile"] == after]
            else:
                stats = pools[worker]
                group = [r for r in records if r["size"] == size]
            if int(stats["thermal_slowdown_samples"]):
                raise ValueError("Check GPU clock limits")
            if len(group) != 16 or any(
                int(r["turn"]) != i // 2 for i, r in enumerate(group)
            ):
                raise ValueError("Unexpected command order")
            commands_here = []
            for i, r in enumerate(group):
                if index and settings[0]["entries"][i]["id"] != r["case"]:
                    raise ValueError("The mixed trials do not match")
                question = r["role"] == "query"
                commands_here.append(
                    {
                        "id": r["case"],
                        "slot": "AB"[int(r["slot"])],
                        "task": r["query"].split("function ")[-1].split("?")[0],
                        "question": question,
                        "first": int(r["first_text_ms"]),
                        "seconds": float(r["command_s"]),
                        "reused": int(r["reused"]),
                        "exact": int(r["exact"]),
                        "reply": r["reply"] if question else "",
                        "want": r["expected"] if question else "",
                    }
                )
            settings.append(
                {
                    "entries": commands_here,
                    "peak": int(stats["peak_mib"]),
                    "tokens": int(stats["tokens"]),
                }
            )

    def edits_and_undos(sheet, labels):
        rows = read(f"project-layout/{sheet}")
        if len(rows) != 45:
            raise ValueError("Expected 45 matched project questions")
        by_size = {}
        for size in typing:
            full = [r for r in rows if r["size"] == size]
            if [r["phase"] for r in full] != ["before", "edit", "restore"] * 5:
                raise ValueError("Expected five changes and undos in each project")
            if sum(int(r["active"]) for r in full[1::3]) != 3:
                raise ValueError("Expected three planned and two other edits")

            def answer(r, prefix):
                length = (
                    r["characters"] if "characters" in r else r[prefix + "_characters"]
                )
                return {
                    "file": r["path"].rsplit("/", 1)[-1],
                    "task": r["subject"],
                    "planned": bool(int(r["active"])),
                    "percent": 100 * int(r[prefix + "_first_change"]) / int(length),
                    "first": int(r[prefix + "_first_text_ms"]),
                    "hit": int(r[prefix + "_reused"]),
                    "reply": r[prefix + "_reply"],
                    "correct": bool(int(r[prefix + "_exact"])),
                    "expected": r["expected"],
                }

            by_size[size] = [
                {
                    "correct": sum(int(r[prefix + "_exact"]) for r in full),
                    "seconds": sum(float(r[prefix + "_command_s"]) for r in full),
                    **{
                        phase: [answer(r, prefix) for r in full[i::3]]
                        for i, phase in enumerate(("before", "edits", "restore"))
                    },
                }
                for prefix in labels
            ]
        return by_size

    def lookup_records(sheet, modes, field, lengths):
        records = {}
        rows = read(f"project-layout/{sheet}")
        if len(rows) != sum(lengths):
            raise ValueError(f"Incomplete question comparison in {sheet}")
        for size, count in zip(("32768", "49152", "65536"), lengths, strict=True):
            group = [r for r in rows if r["size"] == size]
            if [int(r[field]) for r in group] != list(range(1, count + 1)):
                raise ValueError(f"Unexpected question order in {sheet}")
            records[size] = [
                {
                    "file": r["path"],
                    "fn": r["subject"],
                    "want": r["expected"],
                    "fresh": r["subset"] == "new",
                    "answers": [
                        {
                            "text": r[mode + "_reply"],
                            "exact": bool(int(r[mode + "_exact"])),
                            "tokens": int(r[mode + "_input"]),
                            "first": int(r[mode + "_first_text_ms"]),
                            "time": round(float(r[mode + "_command_s"]) * 1000),
                            "limit": r[mode + "_finish"] == "length",
                        }
                        for mode in modes
                    ],
                }
                for r in group
            ]
        return records

    def alignments():
        if not (tables / "chat-alignment/alignment_tokens.csv").is_file():
            return []
        rows = read("chat-alignment/alignment_tokens")
        trials = []
        for name in ("alignend", "alignsafe"):
            times = [row for row in rows if row["profile"] == name]
            if len(times) != 16:
                raise ValueError("Expected 16 controlled returns per worker")
            trials.append(times)
        for name in ("alignkey", "alignwrite"):
            if (tables / f"chat-alignment/{name}_tokens.csv").is_file():
                times = read(f"chat-alignment/{name}_tokens")
                if len(times) != 16 or any(x["profile"] != name for x in times):
                    raise ValueError("Unexpected follow-up on prompt boundaries")
                trials.append(times)
        records = []
        for i, group in enumerate(zip(*trials, strict=True), 5):
            a = group[0]
            if (
                int(a["turn"]) != i
                or int(a["previous"]) != i - 2
                or any(
                    a[k] != b[k]
                    for b in group[1:]
                    for k in ("turn", "previous", "log", "asked")
                )
            ):
                raise ValueError("The alignment trials use different schedules")
            records.append(
                {
                    "turn": i,
                    "log": a["log"],
                    "offset": int(a["asked"]) % 64,
                    "matched": all(
                        a[k] == b[k]
                        for b in group[1:]
                        for k in ("digest", "previous_digest")
                    ),
                    "runs": [
                        {
                            k: int(row[k])
                            for k in (
                                "before",
                                "common",
                                "target",
                                "found",
                                "reused",
                                "remainder",
                                "first_ms",
                                "correct",
                            )
                        }
                        for row in group
                    ],
                }
            )
        return records

    def histories():
        if not (tables / "growing-chats/growing_final_commands.csv").is_file():
            return []
        regular = read("growing-chats/growing_commands")
        trials = [
            [x for x in regular if x["profile"] == profile]
            for profile in ("room88", "room90")
        ]
        trials.append(read("growing-chats/growing_final_commands"))
        if (tables / "growing-chats/extended_commands.csv").is_file():
            trials.append(read("growing-chats/extended_commands"))
            if (tables / "growing-chats/latest_commands.csv").is_file():
                trials.append(read("growing-chats/latest_commands"))
                if (tables / "growing-chats/marker_commands.csv").is_file():
                    trials.append(read("growing-chats/marker_commands"))
                if (tables / "growing-chats/fixed_commands.csv").is_file():
                    fixed = read("growing-chats/fixed_commands")
                    trials.extend(
                        [x for x in fixed if x["profile"] == profile]
                        for profile in ("fixedbase", "fixedfile", "fixedturn")
                    )
        if any(len(t) != 34 for t in trials):
            raise ValueError("Expected 17 turns per conversation on each worker")
        audits = {}
        if len(trials) >= 6:
            audit = read("growing-chats/marker_tokens")
            for name in ("turn90", "prior90"):
                for row in (x for x in audit if x["profile"] == name):
                    audits[int(row["turn"]), name] = row
            if len(audits) != 64:
                raise ValueError("Missing prompt boundary measurements")
        totals = [0.0] * len(trials)
        records = []
        for i, group in enumerate(zip(*trials, strict=True)):
            a = group[0]
            if a["case"] != f"pair-1-0-{i}" or any(
                any(row[k] != a[k] for k in ("case", "kind", "task", "log", "expected"))
                for row in group
            ):
                raise ValueError("Two-chat schedules differ")
            histories = [row["history"] for row in group]
            if any(h != histories[1] for h in histories[6:]):
                raise ValueError("The replay must match the reference conversation")
            answers = [(row["reply"], row["finish"]) for row in group]
            steps = []
            for j, row in enumerate(group):
                duration = float(row["client_s"])
                totals[j] += duration
                steps.append(
                    {
                        "input": int(row["input"]),
                        "reused": int(row["reused"]),
                        "output": int(row["output"]),
                        "limited": row["finish"] == "length",
                        "first": int(row["first_ms"]),
                        "context": histories.index(histories[j]),
                        "answer": answers.index(answers[j]),
                        "seconds": duration,
                        "total": totals[j],
                        "correct": None
                        if row["correct"] == ""
                        else bool(int(row["correct"])),
                    }
                )
            records.append(
                {
                    "log": a["log"],
                    "kind": a["kind"],
                    "task": int(a["task"]),
                    "trials": steps,
                    "replies": {
                        str(j): text
                        for j, (text, _) in enumerate(answers)
                        if steps[j]["answer"] == j
                    },
                    "boundary": [
                        {
                            k: int(row[k] or 0)
                            for k in ("previous", "common", "found", "last_safe")
                        }
                        for profile in ("turn90", "prior90")
                        if (row := audits.get((i + 1, profile)))
                    ],
                }
            )
        return records

    def switches():
        path = tables / "growing-chats/return_summary.csv"
        if not path.is_file():
            return []
        rows = read("growing-chats/return_tokens")
        capacity = {r["profile"]: r for r in read("hardware/capacity")}
        switches = []
        for case in read("growing-chats/return_summary"):
            if case["sample"] != "extra_switches":
                continue
            name = case["profile"]
            stream = [r for r in rows if r["profile"] == name]
            if [int(r["turn"]) for r in stream] != list(range(3, 41)):
                raise ValueError(f"Missing chat turn in {name}")
            last = stream[-6:]
            if "".join(r["log"] for r in last) != "ABABAB":
                raise ValueError(f"Unexpected order for {name}")
            switches.append(
                {
                    "name": name,
                    "peak": int(capacity[name]["peak_mib"]),
                    "seconds": float(case["client_s"]),
                    "correct": int(case["correct"]),
                    "hits": [int(r["reused"]) for r in last],
                    "waits": [int(r["first_ms"]) for r in last],
                }
            )
        return switches

    data = {
        "switches": switches(),
        "histories": histories(),
        "alignments": alignments(),
        "indexes": lookup_records(
            "declaration_pairs", ("none", "front", "end"), "turn", (24, 24, 24)
        ),
        "calls": lookup_records("body_pairs", ("none", "end"), "turn", (22, 24, 24)),
        "questions": lookup_records(
            "locate_pairs", ("original", "short", "excerpt"), "task", (22, 24, 24)
        ),
        "orders": edits_and_undos("arrange_pairs", ("original", "tail")),
        "joined": edits_and_undos("joined_pairs", ("tail", "indexed")),
        "rotations": rotations,
        "typing": typing,
        "commands": commands,
        "drafts": drafts,
        "mixed": terminal_pair("two_files_long", 0),
        "bothLarge": [
            [x + y for x, y in zip(a, b, strict=True)]
            for a, b in zip(
                terminal_pair("two_files_large", 4),
                terminal_pair("two_files_repeat", 6),
                strict=True,
            )
        ],
        "file49": priority_times("root49"),
        "file65": priority_times("root65b"),
        "chat": {
            k: float(chat[k])
            for k in (
                "normal_first_ms",
                "retain_first_ms",
                "normal_full_s",
                "retain_full_s",
                "wins",
                "pairs",
                "more_reuse",
                "normal_correct",
                "retain_correct",
            )
        },
        "name": {
            k: float(edits[k])
            for k in (
                "pairs",
                "free_exact",
                "begun_exact",
                "free_wrong_emitted",
                "begun_wrong_emitted",
            )
        },
        "files": {
            name: {
                str(n): [
                    [r["step"], int(r["visible_ms"]), int(r["input"]), int(r["reused"])]
                    for r in clients
                    if r["client"] == name and int(r["band"]) == n
                ]
                for n in (32768, 49152, 65536)
            }
            for name in ("focus", "focus8")
        },
        "project": [
            [float(projects[method][f]) for f in ("return_client_s", "with_checks_s")]
            for method in ("ends", "tail")
        ],
        "edit": [
            [sums(mode, f) for f in ("edits_s", "elapsed_s")]
            for mode in ("neural", "source")
        ],
    }
    page = (tree / "scripts/overview.template").read_text()
    return page.replace("{{revision}}", revision[:10]).replace(
        "{{measures}}", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )


def export(dest, linux=False):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a new output directory")
    if dest.resolve().is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside the checkout")
    if git("status", "--porcelain", "--untracked-files=normal"):
        raise ValueError("Export from a clean, committed checkout")
    revision = git("rev-parse", "--verify", "HEAD").decode().strip()
    with (
        tempfile.TemporaryDirectory(dir=dest.parent) as staging,
        tempfile.TemporaryDirectory() as verify,
    ):
        package = Path(staging) / "kit"
        package.mkdir(mode=0o700)
        archive = package / (PREFIX + ".zip")
        git(
            "archive",
            "--format=zip",
            "--prefix=" + PREFIX + "/",
            "-o",
            str(archive),
            revision,
        )
        count = safe_archive(archive, revision)
        print(revision, count, "files", flush=True)
        with ZipFile(archive) as z:
            z.extractall(verify)
        tree = Path(verify) / PREFIX
        for tool, *args in [
            ["verify.py"],
            ["export_chat.py", package / "qwen35.zip"],
            ["export_long.py", package / "long.zip", "--long"],
            ["export_long.py", package / "focus.zip", "--focus"],
            ["export_long.py", package / "focus8.zip", "--focus8"],
            ["export_long.py", package / "focus-edit.zip", "--focus-edit"],
            ["export_long.py", package / "focus-fast.zip", "--focus-fast"],
            ["export_long.py", package / "focus-ready.zip", "--focus-ready"],
            ["export_long.py", package / "pool90.zip", "--pool90"],
            ["export_long.py", package / "laststep.zip"],
            ["export_long.py", package / "prior90.zip", "--prior90"],
            ["export_long.py", package / "return91.zip", "--return91"],
            ["export_long.py", package / "turn91.zip", "--turn91"],
            ["export_long.py", package / "focus-name.zip", "--focus-name"],
            ["export_long.py", package / "focus-pair.zip", "--focus-pair"],
            ["export_long.py", package / "projects.zip", "--projects"],
            ["export_long.py", package / "projects-during.zip", "--projects-during"],
            ["export_long.py", package / "extended.zip", "--extended"],
            ["export_terminal.py", package / "prompt-english.zip"],
            ["export_terminal.py", package / "prompt-output.zip", "--list", "output"],
        ]:
            subprocess.run(
                [sys.executable, "-SB", "scripts/" + tool, *args], cwd=tree, check=True
            )
        # Derive a separate script from the committed, unmodified Focus release.
        client = Path(verify) / "focus"
        client.mkdir()
        with ZipFile(package / "focus.zip") as z:
            (client / "ask9.py").write_bytes(z.read("focus/ask9.py"))
        subprocess.run(
            [sys.executable, "-SB", "midrange/turn_client.py", client],
            cwd=tree,
            check=True,
        )
        shutil.copyfile(client / "ask_history.py", package / "ask_history.py")
        editor = ""
        tested = tree / "lookup/wide/editor.json"
        if tested.exists():
            width = json.loads(tested.with_name("experiment.json").read_text())[
                "max_width"
            ]
            receipt = json.loads(tested.read_text())
            assert len(receipt) == 4 and all(
                r["streamed"] and r["k"] == width for r in receipt
            )
            subprocess.run(
                [
                    sys.executable,
                    "-SB",
                    "scripts/export_terminal.py",
                    package / "prompt-editor.zip",
                    "--editor",
                    str(width),
                ],
                cwd=tree,
                check=True,
            )
            editor = f"prompt-editor.zip      Edit one function with 15 or {width} proposals and the original output head"
        for name in ("pack_context.py", "ORDER.md"):
            shutil.copyfile(tree / "midrange" / name, package / name)
        export_repro(tree, package / "copy-repro.zip")
        shutil.copyfile(tree / "midrange/explorer.html", package / "focus.html")
        shutil.copyfile(tree / "context/explorer.html", package / "window.html")
        (package / "index.html").write_text(overview(tree, revision))
        for paper in sorted((tree / "pdf").glob("*.pdf")):
            shutil.copyfile(paper, package / paper.name)
        note = GUIDE.format(revision=revision, prefix=PREFIX, editor=editor)
        if linux:
            executable = package / "ask-linux-amd64"
            subprocess.run(
                [
                    "go",
                    "build",
                    "-trimpath",
                    "-buildvcs=false",
                    "-ldflags=-s -w",
                    "-o",
                    str(executable),
                    "ask.go",
                ],
                cwd=tree / "client",
                env=dict(os.environ, CGO_ENABLED="0", GOOS="linux", GOARCH="amd64"),
                check=True,
            )
            executable.chmod(0o700)
            note += (
                "\nask-linux-amd64 is the optional command client for Linux x86-64.\n"
                "It talks only to an existing local server. Read client/README.md\n"
                "inside the full archive. Run from the directory on the server\n"
                "that contains your private endpoint files or supply --dir.\n"
                "The source ZIP includes client/ask.go. The executable stays outside Git.\n"
            )
        (package / "README.txt").write_text(note)
        lines = []
        for path in sorted(package.iterdir()):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            lines.append(f"{digest}  {path.name}\n")
        (package / "SHA256SUMS").write_text("".join(lines))
        dest.mkdir(mode=0o700)
        for path in sorted(package.iterdir()):
            path.rename(dest / path.name)
        print("Verified bundle", dest)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--linux-client",
        action="store_true",
        help="Also cross-compile the console client for Linux x86-64 using Go",
    )
    args = p.parse_args()
    export(args.destination.absolute(), args.linux_client)
