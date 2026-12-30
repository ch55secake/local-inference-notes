"""Export the committed research and the weight-free Linux clients to a new folder."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from stat import S_ISLNK
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "local-inference-notes"
GUIDE = """Local Inference Notes
{revision}

Start with {prefix}.zip. Extract it and open README.md or explorer.html.
The plots, answers, timing traces, and papers work offline. The separate
PDF files here are copies for quick reading. To check the complete archive,
run python3 -SB scripts/verify.py from the extracted folder with Python 3.11+
and Bash. A Git installation also enables historical source checks.

The small ZIP files are optional tools for the prepared Linux GPU host.
Read their README files. Extract into a new directory, never on top of a
running installation. No model, engine, virtual environment or endpoint
is included. Local replay on the laptop requires none of those.

qwen35.zip             Scripts for the measured HTTP service and chat client
long.zip               Recommended 131,072-token service with a BF16 cache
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
            ["export_long.py", package / "extended.zip", "--extended"],
            ["export_terminal.py", package / "prompt-english.zip"],
            ["export_terminal.py", package / "prompt-output.zip", "--list", "output"],
        ]:
            subprocess.run(
                [sys.executable, "-SB", "scripts/" + tool, *args], cwd=tree, check=True
            )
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
