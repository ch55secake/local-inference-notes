"""Run the offline replay and check published links, archives and derived results."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache"}
BLOCKED = {
    ".local",
    ".safetensors",
    ".pt",
    ".pth",
    ".so",
    ".gguf",
    ".bin",
    ".npz",
    ".pid",
    ".pkl",
    ".pem",
    ".key",
    ".onnx",
    ".dylib",
    ".ckpt",
    ".p12",
    ".log",
}
SIGNATURE = re.compile(
    rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|github_pat_[a-zA-Z0-9_]{30,}|gh[pousr]_[a-zA-Z0-9_]{30,}|hf_[A-Za-z0-9]{32,}|sk-[A-Za-z0-9_-]{35,}|AKIA[A-Z0-9]{16}"
)


def tree():
    # Only walk the research tree. Do not follow symlinks into a hardware installation.
    for folder, sub, files in os.walk(ROOT, followlinks=False):
        sub[:] = [n for n in sub if n not in SKIP]
        for f in files:
            p = Path(folder) / f
            if p.is_symlink():
                raise RuntimeError(f"Unexpected symlink {p.relative_to(ROOT)}")
            if f == ".DS_Store":
                continue
            yield p


def audit():
    checked = links = 0
    page = ROOT / "explorer.html"
    script = '<script type="application/json" id="data">'
    data = json.loads(page.read_text().split(script, 1)[1].split("</script>", 1)[0])
    studies = {s["id"]: s["cases"] for s in data}
    assert len(studies) == len(data)
    for series in data:
        source = (ROOT / series["source"]).resolve()
        assert source.is_relative_to(ROOT) and source.is_file(), source
    for p in tree():
        rel = p.relative_to(ROOT)
        if (
            p.suffix.lower() in BLOCKED
            or p.name in (".env", "tokenizer.json", "id_rsa")
            or any(
                k in rel.parts for k in ("models", "weights", "engine-cache", "headers")
            )
        ):
            raise ValueError(f"Unexpected runtime file {rel}")
        checked += 1
        if p.stat().st_size > 40 * 2**20:
            raise ValueError(f"Oversized file {rel}")
        data = p.read_bytes()
        if SIGNATURE.search(data):
            raise ValueError(f"Possible private credential in {rel}")
        if p.suffix != ".md":
            continue
        for url in re.findall(r"\]\(([^)\s]+)\)", data.decode()):
            u = urlsplit(url)
            if u.scheme in ("http", "https", "mailto"):
                continue
            target = (p.parent / unquote(u.path)).resolve() if u.path else p
            if (
                u.scheme
                or u.netloc
                or not target.is_relative_to(ROOT)
                or not target.exists()
            ):
                raise ValueError(f"Broken link in {rel} to {url}")
            if u.fragment and target.suffix == ".md":
                titles = re.findall(
                    r"^#+\s+(.+)$", target.read_text(), flags=re.MULTILINE
                )
                ids = {
                    re.sub(r"[^\w -]", "", s.strip().lower()).replace(" ", "-")
                    for s in titles
                }
                if unquote(u.fragment) not in ids:
                    raise ValueError(f"Bad heading link in {rel} to {url}")
            if u.fragment and target == page:
                name, i, *cursor = unquote(u.fragment).split("/")
                assert name in studies and 1 <= int(i) <= len(studies[name]), url
                item = studies[name][int(i) - 1]
                if cursor:
                    assert len(cursor) == 1 and item["pieces"]
                    assert (
                        2
                        <= int(cursor[0])
                        <= min(item["a"]["count"], item["b"]["count"])
                    ), url
            links += 1
    print(f"Checked {checked} files and {links} repository links.", flush=True)


def run(*cmd, folder=ROOT):
    result = subprocess.run(
        [sys.executable, "-SB", *map(str, cmd)],
        cwd=folder,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        print(result.stdout[-1800:])
        print(result.stderr[-3200:], file=sys.stderr)
        result.check_returncode()
    return result.stdout


def same(a, b):
    if a.read_bytes() != b.read_bytes():
        raise ValueError(f"Regenerated {a.name} differs from committed copy")


def stage_checks(tmp):
    history = ROOT / "provenance"
    combined = tmp / "combined"
    run("lookup/stage_lookup.py", combined, "--sampling")
    source = (history / "combined.sha256").read_text().splitlines()
    parallel = tmp / "parallel"
    run("dflash/prepare.py", parallel)
    same(parallel / "SHA256SUMS", history / "parallel.sha256")
    targets = tmp / "targets"
    run("projection/stage_targets.py", targets)
    same(targets / "SHA256SUMS", history / "projection.sha256")
    wide = tmp / "wide"
    run("lookup/wide.py", wide)
    same(wide / "SHA256SUMS", history / "wide.sha256")
    initial = tmp / "initial-wide"
    run("lookup/wide.py", initial, "--first-attempt")
    same(initial / "SHA256SUMS", history / "wide-initial.sha256")
    original = tmp / "original"
    run("lookup/stage_original.py", original)
    same(original / "SHA256SUMS", history / "original.sha256")
    assert len(source) == 22
    git = shutil.which("git")
    if git:
        subprocess.run(
            [git, "apply", "--no-index", str(history / "before-copy.patch")],
            cwd=combined,
            check=True,
        )
    assert [s.split("  ", 1)[1] for s in source] == [
        s.split("  ", 1)[1] for s in (combined / "SHA256SUMS").read_text().splitlines()
    ]
    for line in source:
        digest, name = line.split("  ", 1)
        if name == "terminal.py" and not git:
            continue
        assert (combined / name).resolve().is_relative_to(combined.resolve())
        assert hashlib.sha256((combined / name).read_bytes()).hexdigest() == digest
    # The older measurement predates support for custom widths. Restore the
    # exact source in this temporary directory only. No staged code is run.
    if not git:
        print("Git unavailable. Skipping the historical source patch.", flush=True)
        return
    first = tmp / "first"
    run("vocabulary/stage.py", first)
    subprocess.run(
        ["git", "apply", "--no-index", str(history / "first-run.patch")],
        cwd=first,
        check=True,
    )
    lines = (history / "lists.sha256").read_text().splitlines()
    assert len(lines) == 15
    for line in lines:
        digest, name = line.split("  ", 1)
        assert (first / name).resolve().is_relative_to(first.resolve())
        assert hashlib.sha256((first / name).read_bytes()).hexdigest() == digest
    print("The original and combined stages match their recorded sources.", flush=True)


def terminal_receipt():
    path = ROOT / "vocabulary/data/lengths/terminal.json"
    rows = json.loads(path.read_text())
    assert [(r["mode"], r["width"], r["inserted"]) for r in rows] == [
        ("chat", 4, 0),
        ("edit", 6, 2),
        ("edit", 8, 2),
        ("code", 4, 0),
        ("chat", 4, 0),
    ]
    assert rows[0]["reply"] == rows[-1]["reply"] == "Apple"
    assert rows[1]["reply"] == rows[2]["reply"] == "def size(n=12):\n    return n"
    assert rows[3]["reply"] == "`count = 12`"
    for r in rows:
        name = "english+input" if r["mode"] == "edit" else "english"
        assert r["report"].endswith(f"{name} with {r['width']} drafts, finish stop")


def editor_receipt():
    folder = ROOT / "lookup/wide"
    width = json.loads((folder / "experiment.json").read_text())["max_width"]
    tests = json.loads((folder / "editor.json").read_text())
    assert width == 19
    assert [(t["language"], t["policy"]) for t in tests] == [
        ("Python", "native"),
        ("Go", "weighted"),
        ("JavaScript", "native"),
        ("Python", "weighted"),
    ]
    assert [t["reply"] for t in tests] == [
        "def size(n=12):\n    return n",
        "func size() int {\n\treturn 12\n}",
        "function size(){\n return 12;\n}",
        "def size(n=12):\n    return n",
    ]
    for t in tests:
        assert t["finish"] == "stop"
        assert t["streamed"] and t["k"] == width and t["reply"].strip()
        assert t["report"].endswith(
            f"{t['policy']} with {width} drafts, finish {t['finish']}"
        )


def serial_followups(tmp):
    def compare(folder, program, sheets, *args, prefix=""):
        dest = tmp / (prefix + program)
        dest.mkdir()
        print(run(f"{folder}/{program}.py", "--out", dest, *args).strip(), flush=True)
        for sheet in sheets.split():
            name = prefix + sheet + ".csv"
            same(dest / name, ROOT / folder / name)

    common = "summary paired cohorts gpu "
    compare("lookup", "results", common + "rounds choice")
    compare("lookup", "factors", "factors")
    compare(
        "lookup",
        "head_results",
        common + "rounds targets",
        "--compare",
        ROOT / "lookup/data",
        prefix="head_",
    )
    compare("lookup", "factors", "factors", "--original", prefix="head_")
    compare("lookup", "stability", "stability", prefix="head_")
    compare(
        "lookup",
        "wide_results",
        common + "rounds factors language language_pairs aggregate cross",
        prefix="wide_",
    )
    compare("lookup", "stability", "stability", "--wide", prefix="wide_")
    compare("sampling", "assess", common + "repetition")
    compare("dflash", "replay", common + "rounds")
    compare("projection", "verify_scores", common + "rounds diagnostics changes starts")


def build_checks(tmp):
    import test_console

    terminal_receipt()
    editor_receipt()

    stage_checks(tmp)
    out = tmp / "chat.zip"
    print(run("scripts/export_chat.py", out).strip(), flush=True)
    with ZipFile(out) as z:
        assert len(z.namelist()) == 51
        for n in z.namelist():
            assert n.startswith("qwen35/") and ".." not in Path(n).parts
            assert Path(n).suffix not in BLOCKED
        for line in z.read("qwen35/SHA256SUMS").decode().splitlines():
            expected, rel = line.split("  ", 1)
            assert hashlib.sha256(z.read("qwen35/" + rel)).hexdigest() == expected
    for mode in ("english", "output"):
        target = tmp / f"terminal-{mode}.zip"
        print(
            run("scripts/export_terminal.py", target, "--list", mode).strip(),
            flush=True,
        )
        prefix = f"prompt-{mode}/"
        with ZipFile(target) as z:
            assert len(z.namelist()) == 19
            for name in z.namelist():
                assert name.startswith(prefix) and ".." not in Path(name).parts
                assert Path(name).suffix not in BLOCKED
            manifest = z.read(prefix + "SHA256SUMS").decode().splitlines()
            assert len(manifest) == 18
            for line in manifest:
                digest, rel = line.split("  ", 1)
                assert hashlib.sha256(z.read(prefix + rel)).hexdigest() == digest
            orders = json.loads(z.read(prefix + "swift/rake_swift/orders.json"))
            assert list(orders) == [mode] and len(set(orders[mode])) == 40960
            assert z.read(prefix + "list.txt").decode().strip() == mode
            z.extractall(tmp)
        app = tmp / prefix
        subprocess.run(["bash", "-n", "console.sh"], cwd=app, check=True)
        assert "--edit" in run("terminal.py", "--help", folder=app)
        test_console.check_stream(app)
        if mode == "english":
            complete = test_console.check_shell(app, tmp)
            print(
                "Console pipelines passed. Shell preflight",
                "passed." if complete else "skipped on this host.",
                flush=True,
            )
        allowed = {p.name for p in app.iterdir()}
        assert not allowed.intersection(
            {"prompts.json", "models", "result.jsonl", "samples.gpu", ".venv"}
        )
    for width in (19,):
        trial = tmp / f"editor-{width}"
        trial.mkdir()
        target = trial / "editor.zip"
        print(
            run("scripts/export_terminal.py", target, "--editor", width).strip(),
            flush=True,
        )
        prefix = "prompt-editor/"
        with ZipFile(target) as z:
            assert sorted(z.namelist()) == sorted(
                prefix + name
                for name in (
                    "README.md",
                    "SHA256SUMS",
                    "terminal.py",
                    "original.py",
                    "engine.py",
                    "rake_align.py",
                    "width.txt",
                    "console.sh",
                    "editor.py",
                )
            )
            assert z.read(prefix + "width.txt") == f"{width}\n".encode()
            records = z.read(prefix + "SHA256SUMS").decode().splitlines()
            assert len(records) == 8
            for line in records:
                digest, name = line.split("  ", 1)
                assert hashlib.sha256(z.read(prefix + name)).hexdigest() == digest
            z.extractall(trial)
        app = trial / "prompt-editor"
        assert "--interactive" in run("editor.py", "--help", folder=app)
        subprocess.run(["bash", "-n", "console.sh"], cwd=app, check=True)
        test_console.check_editor(app, width)
        test_console.check_shell(app, trial, editor=True)
    run("hardware/catalogue.py")
    run("client/parity.py", "--out", tmp / "requests.json")
    same(tmp / "requests.json", ROOT / "client/requests.json")
    run("client/results.py", "--out", tmp)
    for sheet in ("summary.csv", "paired.csv"):
        same(tmp / sheet, ROOT / "client" / sheet)
    run("client/compare.py", "--out", tmp)
    for sheet in ("open_summary.csv", "open_pairs.csv", "open_cases.csv"):
        same(tmp / sheet, ROOT / "client" / sheet)
    run(
        "client/latency.py",
        "--table",
        tmp / "open_summary.csv",
        "--out",
        tmp / "latency.svg",
    )
    same(tmp / "latency.svg", ROOT / "client/latency.svg")
    print(
        "Checked both command timings and the 12 reference request modes.", flush=True
    )
    run("-m", "unittest", "test_payload", folder=ROOT / "hardware")
    run("hardware/payload.py", "--out", tmp)
    same(ROOT / "hardware/payload.csv", tmp / "payload.csv")
    catalog = json.loads((ROOT / "hardware/catalogue.json").read_text())
    rev = json.loads((ROOT / "hardware/revisions.json").read_text())
    assert {x["repo"]: x["revision"] for x in catalog} == rev
    for x in catalog:
        assert all(
            sum(v["parts"].values()) > 0 and v["bytes"] > 0 for v in x["files"].values()
        )
    for job, outputs in [
        ("analyse", ["summary", "paired"]),
        ("screen", ["coverage"]),
        ("generalize", ["holdout"]),
        ("boundaries", ["boundaries", "boundary_cases"]),
        ("proof", ["observed"]),
        ("cohorts", ["cohorts", "secondary"]),
        ("device", ["device"]),
    ]:
        run(f"vocabulary/{job}.py", "--out", tmp)
        for name in outputs:
            same(tmp / (name + ".csv"), ROOT / "vocabulary" / (name + ".csv"))
    run("-m", "unittest", "test_study", folder=ROOT / "vocabulary")
    run("-m", "unittest", "test_lookup", folder=ROOT / "lookup")
    run("lookup/capacity.py")
    run("-m", "unittest", "test_sampling", folder=ROOT / "sampling")
    run("-m", "unittest", "test_stage", folder=ROOT / "dflash")
    run("-m", "unittest", "test_heads", folder=ROOT / "projection")
    run("-m", "unittest", "test_context", folder=ROOT / "context")
    context = tmp / "context"
    run("context/report.py", "--out", context)
    if {p.name for p in context.glob("*.csv")} != {
        p.name for p in (ROOT / "context").glob("*.csv")
    }:
        raise ValueError("The context summary inventory changed")
    for summary in context.glob("*.csv"):
        same(summary, ROOT / "context" / summary.name)
    run("context/view.py", "--out", context / "explorer.html")
    same(context / "explorer.html", ROOT / "context/explorer.html")
    first, second = context / "long.zip", context / "rebuild.zip"
    print(run("scripts/export_long.py", first).strip(), flush=True)
    run("scripts/export_long.py", second)
    same(first, second)
    big = context / "extended.zip"
    print(run("scripts/export_long.py", big, "--extended").strip(), flush=True)
    with ZipFile(big) as z:
        assert b"--max-model-len 262144" in z.read("extended/serve.sh")
        assert b"--kv-cache-dtype int8_per_token_head" in z.read(
            "extended/swift/launch.sh"
        )
        assert z.testzip() is None
    print("Long-context timings, paired trials and client match.", flush=True)
    run("lookup/transfer.py")
    run("explorer/blocks.py")
    run("lookup/simulations.py", "--out", tmp)
    for sheet in ("screen.csv", "screen_cases.jsonl"):
        same(tmp / sheet, ROOT / "lookup" / sheet)
    print("Copy proposals, source edits and request isolation passed.", flush=True)
    serial_followups(tmp)
    run("residency/analyse.py", "--out", tmp)
    for sheet in ("controls.csv", "idle.csv"):
        same(tmp / sheet, ROOT / "residency" / sheet)
    if os.name == "posix":
        run("-m", "unittest", "test_pages", folder=ROOT / "residency")
    print(
        "Token coverage, step bounds, paired intervals and request order passed.",
        flush=True,
    )
    page = tmp / "explorer.html"
    print(run("explorer/build.py", "--out", page).strip(), flush=True)
    same(page, ROOT / "explorer.html")
    run("explorer/figure.py", "--out", tmp / "edits.svg")
    same(tmp / "edits.svg", ROOT / "explorer/edits.svg")
    run("explorer/figure.py", "--copy", "--out", tmp / "copy.svg")
    same(tmp / "copy.svg", ROOT / "explorer/copy.svg")
    for script, name in [
        ("tables", "01-prompt-vocabulary"),
        ("clients", "02-command-latency"),
        ("copying", "03-source-proposals"),
        ("projections", "04-scoring-costs"),
        ("windows", "05-long-context"),
    ]:
        tex = script + ".tex"
        run(f"paper/{script}.py", "--out", tmp / tex)
        same(tmp / tex, ROOT / "paper" / tex)
        pdf = (ROOT / f"pdf/{name}.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    print("Paper tables and README figure match the observations.", flush=True)


if __name__ == "__main__":
    if not __debug__ or sys.version_info < (3, 11):
        raise RuntimeError("Use Python 3.11+ with assertions")
    os.environ.pop("PYTHONOPTIMIZE", None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-archive", action="store_true", help="Omit the original eight studies"
    )
    args = parser.parse_args()
    audit()
    with tempfile.TemporaryDirectory() as tmp:
        build_checks(Path(tmp))
    if not args.skip_archive:
        print(run("scripts/replay.py"), end="")
    print("Offline checks complete.")
