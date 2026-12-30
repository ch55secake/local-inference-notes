"""Offline verification of the original RTX 3060 series. No model or endpoint needed."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    ".": [
        "validate.py",
        "audit_edits.py",
        "load_report.py",
        "speed_sweep.py",
        "paired.py qe3b int4d3",
        "paired.py ng31 gap31",
        "paired.py holdold holdfast",
        "paired.py holdoldb holdfastb",
        "paired.py holdplain holdnative",
        "paired.py holdnative holdedit",
    ],
    "prose": ["analyse.py"],
    "qwen35": [
        "analyse.py",
        "review.py",
        "greedy.py results/q9base.greedy results/q9share.greedy",
    ],
    "qwen35/speed": ["report.py"],
    "qwen35/latency": ["review.py", "viewer.py"],
    "qwen35/boost": [
        "test_profiles.py",
        "review.py",
        "greedy.py results/bref.greedy results/qs9a.greedy",
        "pilots/overlap.py results/bprobe.overlap",
    ],
    "qwen35/warm": ["bundle.py"],
    "qwen35/stride": ["bundle.py"],
}


def run(cwd, command, verbose):
    proc = subprocess.run(
        [sys.executable, "-SB", *command.split()],
        cwd=cwd,
        capture_output=True,
        check=False,
        text=True,
    )
    if proc.returncode or verbose:
        print(proc.stdout if verbose else proc.stdout[-1250:], end="")
        print(proc.stderr, end="", file=sys.stderr)
    proc.check_returncode()
    return proc.stdout


def installed(root, verbose):
    src = root / "qwen35"
    dest = root.parent / "client"
    run(src / "stride", "addon.py " + dest.name, verbose)
    (src / "stride" / dest.name).rename(dest)
    origin = json.loads((ROOT / "provenance/installed.json").read_text())
    for name, folder, changes in [
        ("base", src / "warm/install", {"README.txt", "chat9.sh"}),
        ("stride", dest, {"README.md", "chat9.sh", "SHA256SUMS"}),
    ]:
        calculated = {
            f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in folder.rglob("*")
            if f.is_file()
        }
        if calculated.keys() != origin[name].keys():
            raise ValueError(f"File inventory differs for {name}")
        different = {k for k in calculated if calculated[k] != origin[name][k]}
        if different != changes:
            raise ValueError(f"Unexpected differences in {name}: {different ^ changes}")
        print(
            f"  {name:18} {len(calculated)} files, {len(changes)} documented differences"
        )
    for line in (dest / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((dest / name).read_bytes()).hexdigest() != expected:
            raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--only", choices=tuple(STUDIES))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable Python assertions")
    os.environ.pop("PYTHONOPTIMIZE", None)
    with tempfile.TemporaryDirectory() as temp:
        source = ROOT / "rtx3060"
        root = Path(temp) / "rtx3060"
        ignore = shutil.ignore_patterns(
            "*.zip",
            "*.local",
            "*.log",
            "*.pid",
            "__pycache__",
            "models",
            "engine-cache",
            "work",
            "headers",
            ".venv",
            ".*",
        )
        if any(p.is_symlink() for p in source.rglob("*")):
            raise RuntimeError("Use a clean checkout without symlinks")
        shutil.copytree(source, root, ignore=ignore)
        installed(root, args.verbose)
        for folder, cmds in STUDIES.items():
            if args.only and args.only != folder:
                continue
            for cmd in cmds:
                stdout = run(root / folder, cmd, args.verbose)
                if (
                    cmd == "speed_sweep.py"
                    and stdout != (root / "speed-sweep.csv").read_text()
                ):
                    raise ValueError("Different sweep")
            print(
                f"  {folder if folder != '.' else 'qwen3':18} {len(cmds)} replay commands passed",
                flush=True,
            )
        changed = []
        for p in root.rglob("*"):
            f = source / p.relative_to(root)
            if p.is_file() and f.is_file() and p.read_bytes() != f.read_bytes():
                changed.append(str(p.relative_to(root)))
        if changed:
            raise ValueError(f"Regenerated files differ: {changed}")
        print("All regenerated files match.")


if __name__ == "__main__":
    main()
