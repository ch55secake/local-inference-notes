"""Build a disposable, single-process vLLM vocabulary experiment on the laptop."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import screen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WARM = screen.ARCHIVE / "warm"


def replace(p, old, new):
    text = p.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected source in {p.name} for {old!r}")
    p.write_text(text.replace(old, new))


def orders(n):
    en, other = screen.templates()
    if n == 40960:
        return {"english": en, "output": other}
    if not 512 <= n < 40960 or n % 256:
        raise ValueError("Expected 512 to 40960 rows aligned to 256")
    rank = screen.ranking(
        en, other, [r for r in screen.records() if r["group"] == "fit"]
    )
    return {"mixed": rank[:n]}


def plugin(dest, lists):
    base = WARM / "install/swift"
    package = dest / "swift/rake_swift"
    package.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        base / "rake_swift-1.0.dist-info", package.parent / "rake_swift-1.0.dist-info"
    )
    for file in ("__init__.py", "draft_marlin.py", "shared_mtp.py", "SOURCES.md"):
        shutil.copyfile(base / "rake_swift" / file, package / file)
    shutil.copyfile(HERE / "bank.py", package / "bank.py")
    (package / "orders.json").write_text(
        json.dumps(lists, separators=(",", ":")) + "\n"
    )
    init = package / "__init__.py"
    replace(init, "import json\n", "")
    replace(init, "from pathlib import Path\n", "")
    replace(
        init, "draft_marlin, on_demand, shared_mtp", "bank, draft_marlin, shared_mtp"
    )
    replace(init, "    on_demand.install()\n", "")
    replace(
        init,
        "    rows = 1024 * (40 if ranked else 48)",
        """    if not ranked:
        raise RuntimeError("Only the 4B Sprint profile is supported")
    orders = bank.read_orders()
    rows = len(next(iter(orders.values())))""",
    )
    replace(
        init,
        """                order = json.loads((Path(__file__).parent / "freq.json").read_text())[
                    "ids"
                ][:rows]""",
        """                head, rest = bank.split(next(iter(orders.values())))
                order = head + rest""",
    )
    replace(init, "sorted(order), dtype=torch.long", "order, dtype=torch.long")
    replace(
        init,
        "            del scores",
        """            del scores
            bank.install(draft, spec, orders, compact, select, draft_marlin.build)""",
    )
    replace(
        init,
        '            "Optional FLy only for marked text requests.",',
        '            "Serial proposal experiment, no relaxed mode.",',
    )
    replace(
        package / "draft_marlin.py",
        "    return run\n",
        "    run.storage = (packed, scales)\n    return run\n",
    )
    compile(init.read_text(), str(init), "exec")


def prompts():
    for name in (
        "xpatches",
        "xconfirm",
        "xfresh",
        "everyday",
        "hold",
        "checks",
        "position",
    ):
        path = (
            screen.ARCHIVE
            / "stride/data"
            / (name + (".trace" if name == "position" else ".jsonl"))
        )
        for r in map(json.loads, path.read_text().splitlines()):
            if r.get("k") != 4 or (
                name == "position" and r["suite"] != "placement-last"
            ):
                continue
            group = {
                "xpatches": "edits",
                "xconfirm": "edits",
                "xfresh": "functions" if r["case"].startswith("code-") else "stories",
                "everyday": "chat",
                "hold": "chat",
                "checks": "checks",
                "position": "last",
            }[name]
            yield {
                "group": group,
                "case": name + "-" + r["case"],
                "prompt": r["prompt"],
                "seed": r["seed"],
                "cap": r["limit"],
                "temperature": r["temperature"],
                "prompt_tokens": r["input_tokens"],
                "reference": hashlib.sha256(r["reply"].encode()).hexdigest(),
            }
    custom = HERE / "fresh.json"
    if custom.exists():
        yield from json.loads(custom.read_text())


def stage(dest, n, only=None):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh directory")
    lists = orders(n)
    if only:
        if only not in lists:
            raise ValueError("The requested draft list is unavailable")
        lists = {only: lists[only]}
    dest.mkdir(mode=0o700)
    plugin(dest, lists)
    (dest / "prompts.json").write_text(json.dumps(list(prompts()), indent=1) + "\n")
    for file in ("engine.py", "run.sh", "scope.sh", "terminal.py"):
        shutil.copyfile(HERE / file, dest / file)
    for file in ("LICENSE", "README.md"):
        shutil.copyfile(HERE / "vendor" / file, dest / ("HyperQwen-" + file))
    shutil.copyfile(WARM / "SOURCES.md", dest / "SOURCES.md")
    (dest / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest).as_posix()}\n"
            for p in sorted(dest.rglob("*"))
            if p.is_file()
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rows", type=int, default=40960)
    parser.add_argument("--only", choices=("english", "output", "mixed"))
    args = parser.parse_args()
    stage(args.dest, args.rows, args.only)
