"""Export a separate one-process terminal, without any model or live state."""

import argparse
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "vocabulary"
sys.path.insert(0, str(V))
import stage


def launcher():
    source = (V / "run.sh").read_text()
    start = source.index("venv=$(realpath .venv)")
    end = source.index("\nnvidia-smi --query-gpu=", start)
    shell = (V / "console.sh").read_text()
    assert shell.count("# ENVIRONMENT") == 1
    return shell.replace("# ENVIRONMENT", source[start:end]).encode()


def assemble(folder, name):
    stage.stage(folder, 40960, name)
    names = [
        "terminal.py",
        "engine.py",
        "SOURCES.md",
        "HyperQwen-LICENSE",
        "HyperQwen-README.md",
        "swift/rake_swift-1.0.dist-info/METADATA",
        "swift/rake_swift-1.0.dist-info/entry_points.txt",
        "swift/rake_swift/__init__.py",
        "swift/rake_swift/bank.py",
        "swift/rake_swift/draft_marlin.py",
        "swift/rake_swift/shared_mtp.py",
        "swift/rake_swift/orders.json",
        "swift/rake_swift/SOURCES.md",
    ]
    bundle = {n: (folder / n).read_bytes() for n in names}
    bundle["selector.py"] = (ROOT / "lookup/selector.py").read_bytes()
    bundle["rake_align.py"] = (ROOT / "rtx3060/rake_align.py").read_bytes()
    bundle["console.sh"] = launcher()
    # References outside the standalone ZIP remain identifiable as source paths.
    guide = (V / "TERMINAL.md").read_text()

    def source_path(link):
        label, name = link.groups()
        path = (V / name).resolve()
        assert path.is_file()
        return f"{label} (`{path.relative_to(ROOT)}` in the source archive)"

    bundle["README.md"] = re.sub(
        r"\[([^]]+)\]\((?!https?://)([^)]+)\)", source_path, guide
    ).encode()
    bundle["list.txt"] = (name + "\n").encode()
    bundle["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(bundle[k]).hexdigest()}  {k}\n" for k in sorted(bundle)
    ).encode()
    return bundle


def export(target, name):
    if target.suffix != ".zip" or target.is_symlink() or target.exists():
        raise FileExistsError("Choose a fresh ZIP path")
    if name not in {"english", "output"}:
        raise ValueError(name)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = assemble(Path(tmp) / "fresh", name)
        with ZipFile(target, "x") as z:
            for key, value in sorted(bundle.items()):
                info = ZipInfo("prompt-" + name + "/" + key, (2026, 12, 30, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                z.writestr(info, value, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(target) as z:
            assert z.testzip() is None and z.namelist() == [
                "prompt-" + name + "/" + k for k in sorted(bundle)
            ]
    print(target.name, name, len(bundle), "files", target.stat().st_size, "bytes")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--list", choices=["english", "output"], default="english")
    args = parser.parse_args()
    export(args.target, args.list)
