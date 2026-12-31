"""Export a deterministic, weight-free client to install beside qwen35/stride."""

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "context"))
import build


def export(
    destination,
    extended=False,
    *,
    focus=False,
    focus8=False,
    projects=False,
    projects_during=False,
    focus_edit=False,
    focus_name=False,
    focus_pair=False,
    focus_fast=False,
):
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("Choose a new destination")
    with tempfile.TemporaryDirectory() as tmp:
        if (
            sum(
                (
                    extended,
                    focus,
                    focus8,
                    projects,
                    projects_during,
                    focus_edit,
                    focus_name,
                    focus_pair,
                    focus_fast,
                )
            )
            > 1
        ):
            raise ValueError("Choose one service")
        base = "extended" if extended else "long"
        if focus_fast:
            base = "focus-fast"
        elif focus_pair:
            base = "focus-pair"
        elif focus_name:
            base = "focus-name"
        elif focus_edit:
            base = "focus-edit"
        elif projects or projects_during:
            base = "projects-during" if projects_during else "projects"
        elif focus or focus8:
            base = "focus8" if focus8 else "focus"
        src = Path(tmp) / base
        if (
            focus
            or focus8
            or projects
            or projects_during
            or focus_edit
            or focus_name
            or focus_pair
            or focus_fast
        ):
            sys.path.insert(0, str(ROOT / "midrange"))
            import profile_builder

            profile_builder.assemble(src, **profile_builder.PROFILES[base])
        else:
            build.build(src, **build.PROFILES["expanded" if extended else "aligned"])
        declared = (src / "SHA256SUMS").read_text().splitlines()
        files = {}
        for row in declared:
            expected, name = row.split("  ", 1)
            path = src / name
            if (
                not path.resolve().is_relative_to(src.resolve())
                or path.is_symlink()
                or path.stat().st_size > 2**20
                or path.suffix not in (".md", ".py", ".sh", ".json", ".txt", "")
            ):
                raise ValueError(name)
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("Manifest mismatch")
            files[name] = data
        files["SHA256SUMS"] = (src / "SHA256SUMS").read_bytes()
        with ZipFile(destination, "x") as z:
            for name, data in sorted(files.items()):
                entry = ZipInfo(base + "/" + name, (2026, 12, 30, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = (
                    0o100700 if name.endswith(".sh") else 0o100600
                ) << 16
                z.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(destination) as z:
            if z.testzip() is not None or any(
                z.read(base + "/" + name) != data for name, data in files.items()
            ):
                raise ValueError("Invalid ZIP")
    print(
        f"{destination.name}   {len(files)} files   {destination.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--focus",
        action="store_true",
        help="Build the 32K to 65K chat and file client.",
    )
    group.add_argument(
        "--focus8",
        action="store_true",
        help="Build the file client with the optional INT8 cache.",
    )
    group.add_argument(
        "--extended",
        action="store_true",
        help="Build the optional 262,144-token INT8 service.",
    )
    group.add_argument(
        "--projects",
        action="store_true",
        help="Build the four-draft BF16 worker for switching between changed files.",
    )
    group.add_argument(
        "--projects-during",
        action="store_true",
        help="Build the experimental Projects client with checkpoints during prefill.",
    )
    group.add_argument(
        "--focus-edit",
        action="store_true",
        help="Build the optional BF16 client for verified drafts from the input.",
    )
    group.add_argument(
        "--focus-name",
        action="store_true",
        help="Build the BF16 client with optional function-name continuations.",
    )
    group.add_argument(
        "--focus-pair",
        action="store_true",
        help="Build the BF16 client for two alternating files.",
    )
    group.add_argument(
        "--focus-fast",
        action="store_true",
        help="Build the BF16 file client with seven and thirteen verified source proposals.",
    )
    args = p.parse_args()
    export(
        args.destination,
        args.extended,
        focus=args.focus,
        focus8=args.focus8,
        projects=args.projects,
        projects_during=args.projects_during,
        focus_edit=args.focus_edit,
        focus_name=args.focus_name,
        focus_pair=args.focus_pair,
        focus_fast=args.focus_fast,
    )
