"""Export the BF16 file and chat client (laststep) for a prepared qwen35 installation."""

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

DEFAULT = "laststep"
# Keep the original profile names available for paper replays. Only the INT8
# alternative needs to appear alongside the default in the quick start.
REPLAY = (
    "long",
    "extended",
    "focus",
    "projects",
    "projects-during",
    "focus-edit",
    "focus-name",
    "focus-pair",
    "focus-fast",
    "focus-ready",
    "pool90",
    DEFAULT,
    "prior90",
    "return91",
    "turn91",
)


def export(destination, extended=False, **flags):
    """Accept the original boolean keyword arguments as well as explicit long=True."""
    flags["extended"] = extended
    profiles = {name.replace("-", "_"): name for name in (*REPLAY, "focus8")}
    unknown = flags.keys() - profiles.keys()
    if unknown:
        raise TypeError(f"Unknown client option: {sorted(unknown)}")
    selected = [profiles[key] for key, enabled in flags.items() if enabled]
    if len(selected) > 1:
        raise ValueError("Choose one service")
    base = selected[0] if selected else DEFAULT
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("Choose a new destination")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / base
        if base not in {"long", "extended"}:
            sys.path.insert(0, str(ROOT / "midrange"))
            import profile_builder

            profile_builder.assemble(src, **profile_builder.PROFILES[base])
            if base in {"pool90", "laststep", "prior90", "return91", "turn91"}:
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
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        epilog="For historical builds, including the original --long service, see midrange/VARIANTS.md.",
    )
    p.add_argument(
        "destination", type=Path, help="New ZIP path, for example ../laststep.zip"
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--focus8",
        action="store_true",
        help="Use the optional INT8 attention cache for file questions.",
    )
    for profile in REPLAY:
        group.add_argument("--" + profile, action="store_true", help=argparse.SUPPRESS)
    export(**vars(p.parse_args()))
