"""Copy only the code and test prompts needed for a command timing trial."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
Q = ROOT / "rtx3060/qwen35"


def deck():
    records = map(json.loads, (Q / "stride/data/checks.jsonl").read_text().splitlines())
    return [r for r in records if r["k"] == 4]


def messages():
    prompts = json.loads((ROOT / "vocabulary/fresh.json").read_text())
    return [r["prompt"] for r in prompts if r["group"] == "new-chat"] + [
        "Write me a short essay about cheese",
        "Write me a short essay about chocolate",
        "Tell a friend I can meet at the park on Sunday in one sentence.",
        "Why does the sky look paler near the horizon? Answer in three sentences.",
    ]


def build(out):
    out.mkdir(mode=0o700)
    items = [
        {k: r[k] for k in ("prompt", "case", "seed", "limit", "temperature")}
        for r in deck()
    ]
    (out / "inputs.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n"
    )
    for name in ("messages", "prefill", "sample", "trial", "track"):
        shutil.copyfile(Q / f"warm/{name}.py", out / f"{name}.py")
    installed = json.loads((ROOT / "provenance/installed.json").read_text())["stride"]
    for name in ("ask9.py", "ready9.py"):
        (out / (name + ".sha256")).write_text(installed[name] + "\n")
    (out / "messages.json").write_text(json.dumps(messages(), indent=2) + "\n")
    for name in ("ask.go", "measure.py", "reuse.py"):
        shutil.copyfile(HERE / name, out / name)
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
            for f in sorted(out.iterdir())
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", type=Path)
    build(p.parse_args().stage)
