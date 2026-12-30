"""Export the two measured chat clients without any runtime state."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "rtx3060/qwen35"
MANIFEST = ROOT / "provenance/installed.json"


def export(dest):
    if dest.suffix != ".zip" or dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh .zip destination")
    allowed = json.loads(MANIFEST.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "qwen35"
        for rel in allowed["base"]:
            f = BASE / "warm/install" / rel
            if (
                f.is_symlink()
                or not f.is_file()
                or not f.resolve().is_relative_to((BASE / "warm/install").resolve())
            ):
                raise ValueError("Unexpected source")
            out = folder / rel
            out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(f, out)
        # Stage in a clean copy so a live cache or user endpoint is never traversed.
        clean = Path(tmp) / "sources"
        shutil.copytree(folder, clean / "warm/install")
        shutil.copyfile(BASE / "warm/SOURCES.md", clean / "warm/SOURCES.md")
        stride = clean / "stride"
        stride.mkdir()
        for file in (
            "addon.py",
            "stage.py",
            "options.py",
            "window.py",
            "CHAT.md",
            "bench.py",
            "edits.py",
            "cases.json",
            "contrast.json",
            "fiction.json",
            "patches.json",
            "updates.json",
            "fresh.json",
            "placement.json",
            "placement.py",
            "start.sh",
            "measure.sh",
            "capture.py",
            "client_check.py",
            "lengths.py",
            "concurrent_chat.py",
        ):
            shutil.copyfile(BASE / "stride" / file, stride / file)
        for file in (
            "startup.py",
            "track.py",
            "messages.py",
            "sample.py",
            "prefill.py",
            "trial.py",
            "run.py",
            "tasks.py",
            "outside.py",
            "audit_tasks.py",
            "prompts.json",
            "heldout.json",
        ):
            shutil.copyfile(BASE / "warm" / file, clean / "warm" / file)
        subprocess.run(
            [sys.executable, "-SB", str(stride / "addon.py"), str(folder / "stride")],
            check=True,
        )
        files = {
            p.relative_to(folder).as_posix(): p
            for p in folder.rglob("*")
            if p.is_file()
        }
        names = set(allowed["base"]) | {"stride/" + k for k in allowed["stride"]}
        if set(files) != names or any(f.is_symlink() for f in files.values()):
            raise RuntimeError("Unexpected client file inventory")
        for rel in ("SOURCES.md", "models.json", "fetch_model.py", "prepare.sh"):
            files[rel] = BASE / "warm" / rel
        files["requirements.txt"] = BASE / "warm/data/requirements.txt"
        package = {name: p.read_bytes() for name, p in files.items()}
        package["SHA256SUMS"] = "".join(
            f"{hashlib.sha256(package[n]).hexdigest()}  {n}\n" for n in sorted(package)
        ).encode()
        with ZipFile(dest, "x") as z:
            for name, data in sorted(package.items()):
                info = ZipInfo("qwen35/" + name, (2026, 12, 30, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(dest) as z:
            assert z.testzip() is None
            assert all(
                z.read("qwen35/" + name) == content for name, content in package.items()
            )
    print(f"{dest.name}   {len(package)} files   {dest.stat().st_size:,} bytes")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
