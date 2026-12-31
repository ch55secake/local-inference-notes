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

Open index.html to choose a client and explore all seven papers offline.
Open focus.html to compare retrieval and edits at 32K, 49K and 65K.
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

The other small ZIP files are optional tools for the prepared Linux GPU host.
Read their README files. Extract into a new directory, never on top of a
running installation. No model, engine, virtual environment or endpoint
is included. Local replay on the laptop requires none of those.

qwen35.zip             Scripts for the measured HTTP service and chat client
focus.zip              Tuned for 32K to 65K documents and file updates
ask_history.py         Optional chat client to place beside Focus's ask9.py
focus8.zip             Optional INT8 cache for switching between large files
focus-pair.zip         Optional BF16 worker for two alternating file chats
focus-edit.zip         Optional prompt lookup with a neural fallback for edits
focus-name.zip         Optional function-name continuations for the edit client
focus-fast.zip         Two active file paths and a choice of 7 or 13 source proposals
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
        "copy_plan.csv",
    ]
    files = {name: (tree / "midrange" / name).read_bytes() for name in names}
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
    """Read the verified requests and command logs from Notes 6 and 7."""

    def read(name):
        with (tree / "midrange" / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    clients = read("client")
    sessions = read("edit_sessions")
    projects = {r["option"]: r for r in read("terminal_project_summary")}
    if len(clients) != 30 or len(sessions) != 4 or set(projects) != {"ends", "tail"}:
        raise ValueError("Incomplete terminal comparison")

    def sums(mode, field):
        return sum(float(r[field]) for r in sessions if r["mode"] == mode)

    chat = next(r for r in read("chat_summary") if r["size"] == "all")
    edits = next(
        r
        for r in read("opening_summary")
        if r["size"] == "all" and r["panel"] == "fast"
    )
    history = read("file_chat_summary")
    clocks = [r for r in read("elapsed") if r["launch"] == "roots"]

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
        rows = read(stem + "_summary")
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
    for r in read("proposal_summary"):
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
    for row in read("fast_terminal_summary"):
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
    data = {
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
            ["export_long.py", package / "long.zip"],
            ["export_long.py", package / "focus.zip", "--focus"],
            ["export_long.py", package / "focus8.zip", "--focus8"],
            ["export_long.py", package / "focus-edit.zip", "--focus-edit"],
            ["export_long.py", package / "focus-fast.zip", "--focus-fast"],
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
