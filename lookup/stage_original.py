"""Prepare the original-head GPU comparison. No MTP plugin or reference answers."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import deck


def stage(dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new directory")
    items, _, _ = deck.load()
    dest.mkdir(mode=0o700)
    (dest / "prompts.json").write_text(json.dumps(items, indent=1) + "\n")
    for name in ("engine.py", "run.sh", "scope.sh"):
        shutil.copyfile(deck.V / name, dest / name)
    shutil.copyfile(deck.V.parent / "rtx3060/rake_align.py", dest / "rake_align.py")
    shutil.copyfile(Path(__file__).with_name("original.py"), dest / "original.py")
    edit = deck.stage.replace
    run = dest / "run.sh"
    edit(
        run,
        "export RAKE_PROFILE=sprint4 VLLM_ENABLE_V1_MULTIPROCESSING=0",
        'unset RAKE_PROFILE PYTHONPATH\nexport VLLM_PLUGINS="" VLLM_ENABLE_V1_MULTIPROCESSING=0',
    )
    edit(run, 'export PYTHONPATH="$PWD/swift"\n', "")
    edit(run, '/python" engine.py ', '/python" original.py ')
    manifest = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(dest.iterdir())
    )
    (dest / "SHA256SUMS").write_text(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
