"""Build an isolated MTP stage with one switch in the target projection."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / d) for d in ("vocabulary", "sampling")]
import heads
import stage
import writing


def deck():
    keys = ("case", "group", "temperature", "seed", "cap", "prompt")
    sample = [i for i in writing.records() if i["group"] == "writing"]
    initial = [r for r in stage.prompts() if r["group"] in heads.GROUPS]
    items = [{key: r[key] for key in keys} for r in sample + initial]
    assert len(items) == len({r["prompt"] for r in items}) == 90
    return items


def build(folder):
    stage.stage(folder, 40960, "english")
    (folder / "prompts.json").write_text(json.dumps(deck(), indent=1) + "\n")
    shutil.copyfile(HERE / "heads.py", folder / "heads.py")
    stage.replace(folder / "run.sh", '/python" engine.py ', '/python" heads.py ')
    layer = folder / "swift/rake_swift/draft_marlin.py"
    stage.replace(
        layer,
        "        class LocalProjection:\n",
        "        class LocalProjection:\n            original_projection = original\n\n",
    )
    for script in folder.rglob("*.py"):
        compile(script.read_bytes(), str(script), "exec")
    sums = folder / "SHA256SUMS"
    sums.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(folder).as_posix()}\n"
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p != sums
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
