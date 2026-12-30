"""Make a text-only experimental stage. Supply the draft only on the GPU host."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V = ROOT / "vocabulary"
sys.path[:0] = [str(ROOT / x) for x in ("vocabulary", "sampling", "lookup")]
import parallel
import stage
import stage_original
import writing


def deck():
    fields = ("case", "group", "temperature", "seed", "cap", "prompt")
    sample = [i for i in writing.records() if i["group"] == "writing"]
    initial = [r for r in stage.prompts() if r["group"] in parallel.GROUPS]
    items = [{key: r[key] for key in fields} for r in initial + sample]
    assert len(items) == len({r["prompt"] for r in items}) == 102
    return items


def prepare(dest):
    stage_original.stage(dest)
    (dest / "rake_align.py").unlink()
    (dest / "prompts.json").write_text(json.dumps(deck(), indent=1) + "\n")
    for name in ("fetch.py", "layers.py", "parallel.py"):
        shutil.copyfile(HERE / name, dest / name)
    shutil.copyfile(V / "bank.py", dest / "bank.py")
    source = stage.WARM / "install/swift/rake_swift/draft_marlin.py"
    body = source.read_text().split("\ndef experimental_head(")[0].rstrip()
    assert "def experimental_head" not in body and body.endswith("    return run")
    (dest / "draft_marlin.py").write_text(body + "\n")
    stage.replace(
        dest / "draft_marlin.py",
        "    return run\n",
        "    run.storage = (packed, scales)\n    return run\n",
    )
    order = stage.orders(40960)["output"]
    (dest / "orders.json").write_text(json.dumps({"output": order}) + "\n")
    for name in ("LICENSE", "README.md"):
        shutil.copyfile(V / "vendor" / name, dest / ("HyperQwen-" + name))
    shutil.copyfile(stage.WARM / "SOURCES.md", dest / "SOURCES.md")
    stage.replace(dest / "run.sh", '/python" original.py ', '/python" parallel.py ')
    sums = dest / "SHA256SUMS"
    sums.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in sorted(dest.iterdir())
            if p != sums
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    prepare(p.parse_args().dest)
