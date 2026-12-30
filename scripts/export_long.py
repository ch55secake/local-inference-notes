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


def export(destination, extended=False):
    if destination.is_symlink() or destination.exists():
        raise FileExistsError("Choose a new destination")
    with tempfile.TemporaryDirectory() as tmp:
        base = "extended" if extended else "long"
        src = Path(tmp) / base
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
    p.add_argument(
        "--extended",
        action="store_true",
        help="Build the optional 262,144-token INT8 service.",
    )
    args = p.parse_args()
    export(args.destination, args.extended)
