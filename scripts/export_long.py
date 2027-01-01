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
    focus_ready=False,
    pool90=False,
    laststep=False,
    prior90=False,
    return91=False,
    turn91=False,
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
                    focus_ready,
                    pool90,
                    laststep,
                    prior90,
                    return91,
                    turn91,
                )
            )
            > 1
        ):
            raise ValueError("Choose one service")
        base = "extended" if extended else "long"
        if return91:
            base = "return91"
        elif turn91:
            base = "turn91"
        elif prior90:
            base = "prior90"
        elif laststep:
            base = "laststep"
        elif pool90:
            base = "pool90"
        elif focus_ready:
            base = "focus-ready"
        elif focus_fast:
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
            or focus_ready
            or pool90
            or laststep
            or prior90
            or return91
            or turn91
        ):
            sys.path.insert(0, str(ROOT / "midrange"))
            import profile_builder

            profile_builder.assemble(src, **profile_builder.PROFILES[base])
            if pool90 or laststep or prior90 or return91 or turn91:
                # Preserve measured runtime files. Only the documentation and
                # its manifest entries change when shipping the client.
                proof = (
                    (ROOT / "midrange/data" / base / "manifest.txt")
                    .read_text()
                    .split()[0]
                )
                if (
                    hashlib.sha256((src / "SHA256SUMS").read_bytes()).hexdigest()
                    != proof
                ):
                    raise ValueError(f"Unexpected measured {base} package")
                (src / "README.md").write_bytes(
                    (ROOT / "midrange" / (base.upper() + ".md")).read_bytes()
                )
                instructions = src / "FAST.md"
                instructions.write_text(
                    instructions.read_text().replace("focus-fast", base)
                )
                profile_builder.checksum(src)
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
    group.add_argument(
        "--focus-ready",
        action="store_true",
        help="Add optional file preload while typing to the Focus Fast client.",
    )
    group.add_argument(
        "--pool90",
        action="store_true",
        help="Package the combined BF16 client with vLLM's GPU memory fraction set to 0.90.",
    )
    group.add_argument(
        "--laststep",
        action="store_true",
        help="Refresh both active files through the last prefill chunk with the 0.88 cache setting.",
    )
    group.add_argument(
        "--prior90",
        action="store_true",
        help="Use a recent checkpoint before the chat marker with the 0.90 cache setting.",
    )
    group.add_argument(
        "--return91",
        action="store_true",
        help="Package the two-head BF16 chat client with a 0.91 cache setting.",
    )
    group.add_argument(
        "--turn91",
        action="store_true",
        help="Also request early checkpoints at the Qwen chat boundary.",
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
        focus_ready=args.focus_ready,
        pool90=args.pool90,
        laststep=args.laststep,
        prior90=args.prior90,
        return91=args.return91,
        turn91=args.turn91,
    )
