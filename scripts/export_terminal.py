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


def launcher(folder=V, *, editor=False):
    source = (folder / "run.sh").read_text()
    start = source.index("venv=$(realpath .venv)")
    end = source.index("\nnvidia-smi --query-gpu=", start)
    shell = (V / "console.sh").read_text()
    assert shell.count("# ENVIRONMENT") == 1
    if editor:
        assert "unset RAKE_PROFILE PYTHONPATH" in source[start:end]
        shell = shell.replace('ln -s "$app/swift" swift\n', "")
        shell = shell.replace('"$app/terminal.py"', '"$app/editor.py"')
        assert "swift" not in shell and "editor.py" in shell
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
    return manifest(bundle)


def edit_bundle(folder, width):
    sys.path.insert(0, str(ROOT / "lookup"))
    import wide

    if width not in wide.RESOURCES:
        raise ValueError("Unknown long-block configuration")
    wide.stage(folder)
    # Keep the archival stage intact. The packaged UI also exposes the
    # narrower graph exercised by half of the timed requests.
    edit = folder / "editor.py"
    stage.replace(
        edit,
        "    k = switch.maximum",
        '    k = getattr(switch, "interactive_width", switch.maximum)',
    )
    stage.replace(
        edit,
        "    args = p.parse_args()",
        """    p.add_argument("--drafts", type=int, choices=(15,19), default=15)
    args = p.parse_args()""",
    )
    stage.replace(edit, 'default="native"', 'default="weighted"')
    stage.replace(
        edit,
        "    model, switch = original.start(width)",
        """    model, switch = original.start(width)
    switch.interactive_width = args.drafts""",
    )
    stage.replace(edit, "{width} proposals", "{args.drafts} proposals")
    bundle = {
        n: (folder / n).read_bytes()
        for n in (
            "terminal.py",
            "editor.py",
            "original.py",
            "engine.py",
            "rake_align.py",
        )
    }
    bundle["console.sh"] = launcher(folder, editor=True)
    bundle["README.md"] = (ROOT / "lookup/EDITOR.md").read_bytes()
    bundle["width.txt"] = f"{width}\n".encode()
    return manifest(bundle)


def manifest(bundle):
    bundle["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(bundle[k]).hexdigest()}  {k}\n" for k in sorted(bundle)
    ).encode()
    return bundle


def export(target, name, width=None):
    if target.suffix != ".zip" or target.is_symlink() or target.exists():
        raise FileExistsError("Choose a fresh ZIP path")
    if name not in {"english", "output", "editor"}:
        raise ValueError(name)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "fresh"
        bundle = (
            edit_bundle(folder, width) if name == "editor" else assemble(folder, name)
        )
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", choices=["english", "output"], default="english")
    mode.add_argument(
        "--editor",
        type=int,
        choices=[19],
        metavar="LENGTH",
        help="Build the dedicated edit terminal with 15 and 19 proposals.",
    )
    args = parser.parse_args()
    export(args.target, "editor" if args.editor else args.list, args.editor)
