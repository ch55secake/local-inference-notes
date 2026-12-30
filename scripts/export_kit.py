"""Export the committed research and the weight-free Linux clients to a new folder."""

import argparse
import hashlib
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
prompt-english.zip     Separate single-user terminal using the English list
prompt-output.zip      Same experiment with the output-ranked list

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


def export(dest):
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
            ["export_terminal.py", package / "prompt-english.zip"],
            ["export_terminal.py", package / "prompt-output.zip", "--list", "output"],
        ]:
            subprocess.run(
                [sys.executable, "-SB", "scripts/" + tool, *args], cwd=tree, check=True
            )
        for paper in sorted((tree / "pdf").glob("*.pdf")):
            shutil.copyfile(paper, package / paper.name)
        (package / "README.txt").write_text(
            GUIDE.format(revision=revision, prefix=PREFIX)
        )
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
    export(p.parse_args().destination.absolute())
