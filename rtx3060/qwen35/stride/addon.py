"""Build an optional standalone chat directory beside an existing 4B installation."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path

from stage import stage

HERE = Path(__file__).resolve().parent
FILES = ("serve.sh", "ready9.py", "status9.py", "ask9.py", "stop.sh")
HEADER = """#!/bin/bash
# Optional single-stream Sprint 4B profile. Uses the parent installation read-only for code and weights.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[a-zA-Z0-9_-]+$ || ${2:-sprint4} != sprint4 ]]; then
    echo "Usage: bash chat9.sh NAME [sprint4]" >&2
    exit 2
fi
set -- "$1" sprint4
for item in .venv models engine-cache headers; do
    if [[ ! -d "../$item" ]]; then echo "Missing ../$item from the existing 4B installation." >&2; exit 1; fi
    if [[ ! -e "$item" && ! -L "$item" ]]; then ln -s "../$item" "$item"; fi
    [[ -L "$item" && "$(realpath "$item")" == "$(realpath "../$item")" ]] || { echo "Unexpected path $item." >&2; exit 1; }
done
"""


def launch(text):
    begin = "    swift|swift4|sprint4)\n"
    stop = " ;;\n    fast)"
    if text.count(begin) != 1 or text.count(stop) != 1:
        raise ValueError("Unrecognised base launcher")
    branch = text.split(begin, 1)[1].split(stop, 1)[0]
    reset = next(
        row for row in text.splitlines() if row.startswith("unset TEMP_RUNTIME")
    )
    return (
        HEADER
        + reset
        + "\n"
        + "\n".join(line.removeprefix("        ") for line in branch.splitlines())
        + "\n"
    )


def build(out):
    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose a fresh location")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "staged"
        stage(source, longer=True)
        out.mkdir(mode=0o700)
        for f in FILES:
            shutil.copy2(source / f, out / f)
        shutil.copytree(source / "swift", out / "swift")
        (out / "chat9.sh").write_text(launch((source / "chat9.sh").read_text()))
        shutil.copy2(HERE / "CHAT.md", out / "README.md")
        shutil.copy2(HERE.parent / "warm/SOURCES.md", out / "SOURCES.md")
        files = []
        for p in sorted(out.rglob("*")):
            if p.is_symlink() or p.name.startswith(".") or p.name == "__pycache__":
                raise ValueError("Unexpected file")
            if p.is_file():
                p.chmod(0o600)
                files.append(
                    f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}"
                )
        (out / "SHA256SUMS").write_text("\n".join(files) + "\n")
        (out / "SHA256SUMS").chmod(0o600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    build(args.directory)
