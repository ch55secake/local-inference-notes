"""Run the offline replay and check published links, archives and derived results."""

import argparse
import csv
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

from export_kit import overview

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".idea", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache"}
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


def installed_receipts():
    """Replay the terminal checks against the source files, without a server."""
    root = ROOT / "midrange"
    directory = root / "data" / "installed"

    def read(name):
        return (directory / name).read_text()

    def delays(log):
        return [
            int(t) for t in re.findall(r"^(\d+) ms to first text,", log, re.MULTILINE)
        ]

    source = (root / "board.py").read_text()
    start = source.index("def integrate(")
    expected = source[start : source.index("\n\ndef ", start)].strip()
    assert "lag=0.5" in expected
    expected = expected.replace("lag=0.5", "lag=0.25", 1)
    messages = (ROOT / "rtx3060/qwen35/warm/messages.py").read_text()
    assert re.search(r"^def request\(.*timeout=120\):", messages, re.MULTILINE)
    chat = read("main65-chat.txt")
    switches = read("stepswitch.txt")
    assert delays(chat) == [32758, 122, 134]
    assert delays(switches) == [32723, 32768, 87, 79]
    for log, count in ((chat, 3), (switches, 4)):
        assert log.splitlines().count("120") == count
        assert log.count("64,640 reused") == 2
    samples = list(csv.DictReader(read("temperatures.csv").splitlines()))
    assert "86.75°C reached the 84°C test cutoff" in read("cutoff.txt")
    assert any(row["run"] == "interrupted" for row in samples)
    for name, peak, wait, rate in (
        ("step65", 72.75, 32101, "194.0"),
        ("main65", 72.22, 31660, "193.6"),
    ):
        assert read(f"{name}.status").endswith(f"{name} is ready.\n")
        rows = [row for row in samples if row["run"] == name]
        assert max(float(row["gpu_c"]) for row in rows) == peak
        answers = read(f"{name}-file.txt").splitlines()[2:7]
        assert [line.split()[-5] for line in answers] == [
            "475312",
            "246549",
            "475312",
            "883209",
            "475312",
        ]
        edited = read(f"{name}-edit.txt").split("```python\n")[1].split("\n```")[0]
        assert edited == expected
        preload = read(f"{name}-preload.txt")
        assert delays(preload) == [wait] and "120" in preload.splitlines()
        assert f"({rate} tokens/s including initial delay)" in read(f"{name}-essay.txt")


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


def check_midrange_tables(midrange, rebuilt):
    """Check paths as well as bytes. A misplaced table can break links or a kit."""
    published = midrange / "tables"
    if any(midrange.glob("*.csv")):
        raise ValueError("Move loose midrange CSVs into tables/<topic>/")
    expected = {p.relative_to(published) for p in published.rglob("*.csv")}
    actual = {p.relative_to(rebuilt) for p in rebuilt.rglob("*.csv")}
    if not expected or expected != actual:
        raise ValueError(
            f"Midrange tables differ. Missing {sorted(expected - actual)}, "
            f"unexpected {sorted(actual - expected)}"
        )
    for path in sorted(expected):
        if len(path.parts) != 2:
            raise ValueError(f"Expected a topic directory for {path}")
        same(rebuilt / path, published / path)
    print(f"Checked {len(expected)} midrange tables by topic and content.", flush=True)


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
    print(run("scripts/export_long.py", first, "--long").strip(), flush=True)
    run("scripts/export_long.py", second, "--long")
    same(first, second)
    with ZipFile(first) as z:
        assert "long/serve.sh" in z.namelist()
    big = context / "extended.zip"
    print(run("scripts/export_long.py", big, "--extended").strip(), flush=True)
    with ZipFile(big) as z:
        assert b"--max-model-len 262144" in z.read("extended/serve.sh")
        assert b"--kv-cache-dtype int8_per_token_head" in z.read(
            "extended/swift/launch.sh"
        )
        assert z.testzip() is None
    print("Long-context timings, paired trials and client match.", flush=True)
    run("-m", "unittest", "test_midrange", folder=ROOT / "midrange")
    focus = tmp / "midrange"
    rebuilt = focus / "tables"
    print(run("midrange/results.py", "--out", rebuilt).strip(), flush=True)
    check_midrange_tables(ROOT / "midrange", rebuilt)
    run("midrange/view.py", "--out", focus / "explorer.html")
    same(focus / "explorer.html", ROOT / "midrange/explorer.html")
    archive, repeated = focus / "focus.zip", focus / "again.zip"
    print(run("scripts/export_long.py", archive, "--focus").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--focus")
    same(archive, repeated)
    with ZipFile(archive) as z:
        assert b"--max-model-len 131072" in z.read("focus/serve.sh")
        assert b"--prefix-cache-retention-interval None" in z.read(
            "focus/swift/launch.sh"
        )
        assert (
            z.read("focus/temperatures.py")
            == (ROOT / "midrange/temperatures.py").read_bytes()
        )
        assert b":reload" in z.read("focus/ask9.py")
        assert b"dt = time.perf_counter() - entered" in z.read("focus/ask9.py")
        assert b"elapsed = time.perf_counter() - entered" in z.read("focus/ask9.py")
        assert b"--bare-function" in z.read("focus/ask9.py")
        assert b"--no-text-cache" in z.read("focus/ask9.py")
        assert b'["rake_cache_text"] = True' in z.read("focus/ask9.py")
        assert b'prompt, "separate"' in z.read("focus/ask9.py")
        assert z.read("focus/target.py") == (ROOT / "midrange/target.py").read_bytes()
        assert (
            z.read("focus/try_file.py") == (ROOT / "midrange/try_file.py").read_bytes()
        )
        for band in (32768, 49152, 65536):
            assert f"focus/samples/{band}.json" in z.namelist()
        for name in (
            "recent",
            "staged",
            "refresh",
            "midpoint",
            "pages",
            "wide",
            "text_blocks",
            "followup",
            "page_copy",
            "file_end",
        ):
            assert (
                z.read(f"focus/swift/rake_swift/{name}.py")
                == (ROOT / f"midrange/{name}.py").read_bytes()
            )
        assert "focus/swift/rake_swift/admission.py" not in z.namelist()
        assert all(not key.endswith("copy_toggle.py") for key in z.namelist())
        assert z.testzip() is None
    archive, repeated = focus / "focus8.zip", focus / "again8.zip"
    print(run("scripts/export_long.py", archive, "--focus8").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--focus8")
    same(archive, repeated)
    with ZipFile(archive) as z:
        assert b"--max-model-len 131072" in z.read("focus8/serve.sh")
        assert b"int8_per_token_head" in z.read("focus8/swift/launch.sh")
        assert (
            z.read("focus8/swift/rake_swift/page_copy.py")
            == (ROOT / "midrange/page_copy.py").read_bytes()
        )
        assert (
            z.read("focus8/temperatures.py")
            == (ROOT / "midrange/temperatures.py").read_bytes()
        )
        assert b":reload" in z.read("focus8/ask9.py")
        assert b"dt = time.perf_counter() - entered" in z.read("focus8/ask9.py")
        assert b"elapsed = time.perf_counter() - entered" in z.read("focus8/ask9.py")
        assert (
            z.read("focus8/try_file.py") == (ROOT / "midrange/try_file.py").read_bytes()
        )
        for band in (32768, 49152, 65536):
            assert f"focus8/samples/{band}.json" in z.namelist()
        assert all(not key.endswith("copy_toggle.py") for key in z.namelist())
        assert b"~/qwen35/focus8" in z.read("focus8/README.md")
        assert b"The attention cache is INT8" in z.read("focus8/README.md")
        assert z.read("focus8/swift/rake_swift/file_end.py") == (
            ROOT / "midrange/file_end.py"
        ).read_bytes().replace(b"576", b"1152")
        assert b"The attention cache is BF16" not in z.read("focus8/README.md")
        assert (
            z.read("focus8/swift/rake_swift/mixed.py")
            == (ROOT / "midrange/byte_attention.py").read_bytes()
        )
        assert z.testzip() is None
    archive, repeated = focus / "projects.zip", focus / "projects-again.zip"
    print(run("scripts/export_long.py", archive, "--projects").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--projects")
    same(archive, repeated)
    with ZipFile(archive) as z:
        assert b'"num_speculative_tokens":4' in z.read("projects/swift/launch.sh")
        assert b"rake_anchors" in z.read("projects/ask9.py")
        assert b"CPU_LIMIT = 84" in z.read("projects/temperatures.py")
        assert b"RAKE_YIELD_TO_BUILD" in z.read("projects/temperatures.py")
        assert b"0.93" in z.read("projects/swift/launch.sh")
        for module in ("anchors", "placement", "scope"):
            assert (
                z.read(f"projects/swift/rake_swift/{module}.py")
                == (ROOT / f"midrange/{module}.py").read_bytes()
            )
        assert (
            z.read("projects/try_projects.py")
            == (ROOT / "midrange/try_projects.py").read_bytes()
        )
        assert z.testzip() is None
    archive, repeated = (
        focus / "projects-during.zip",
        focus / "projects-during-again.zip",
    )
    print(
        run("scripts/export_long.py", archive, "--projects-during").strip(), flush=True
    )
    run("scripts/export_long.py", repeated, "--projects-during")
    same(archive, repeated)
    with ZipFile(archive) as z:
        base = "projects-during/"
        assert b'"during"' in z.read(base + "ask9.py")
        assert b'"during"' in z.read(base + "try_projects.py")
        assert b"--checkpoints during" in z.read(base + "README.md")
        assert b"~/qwen35/projects-during" in z.read(base + "README.md")
        assert (
            z.read(base + "swift/rake_swift/active_states.py")
            == (ROOT / "midrange/active_states.py").read_bytes()
        )
        assert z.testzip() is None
    archive, repeated = focus / "focus-edit.zip", focus / "edit-again.zip"
    print(run("scripts/export_long.py", archive, "--focus-edit").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--focus-edit")
    same(archive, repeated)
    with ZipFile(archive) as z:
        base = "focus-edit/"
        assert b"--source-drafts" in z.read(base + "ask9.py")
        assert b'body["cache_salt"]' in z.read(base + "ask9.py")
        assert b"RAKE_YIELD_TO_BUILD" in z.read(base + "temperatures.py")
        assert b"~/qwen35/focus-edit" in z.read(base + "README.md")
        assert (
            z.read(base + "try_edit.py") == (ROOT / "midrange/try_edit.py").read_bytes()
        )
        assert (
            z.read(base + "swift/rake_swift/backoff.py")
            == (ROOT / "midrange/backoff.py").read_bytes()
        )
        assert b"active.neural += 1" in z.read(
            base + "swift/rake_swift/source_proposals.py"
        )
        assert len(json.loads(z.read(base + "samples/changes.json"))) == 12
        for n in (32768, 49152, 65536):
            assert z.read(f"{base}samples/project-{n}.txt").startswith(
                b"Python source snapshot "
            )
        assert z.testzip() is None
    archive, repeated = focus / "focus-pair.zip", focus / "pair-again.zip"
    print(run("scripts/export_long.py", archive, "--focus-pair").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--focus-pair")
    same(archive, repeated)
    with ZipFile(archive) as z:
        base = "focus-pair/"
        digest = hashlib.sha256(z.read(base + "SHA256SUMS")).hexdigest()
        assert (
            digest == "7f3299b62cf1dd80274b986cd9d67a8d6d845a6cf3adc5772079e88dc9013fc9"
        )
        assert (
            z.read(base + "README.md") == (ROOT / "midrange/TWO-CHATS.md").read_bytes()
        )
        assert b"--keep-file" in z.read(base + "ask9.py")
        assert b'data["active_files"]=True' in z.read(base + "serve.sh")
        for part in ("active_files.py", "protect_file.py"):
            assert (
                z.read(base + "swift/rake_swift/" + part)
                == (ROOT / "midrange" / part).read_bytes()
            )
        assert z.testzip() is None
    archive, repeated = focus / "focus-name.zip", focus / "name-again.zip"
    print(run("scripts/export_long.py", archive, "--focus-name").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--focus-name")
    same(archive, repeated)
    with ZipFile(archive) as z:
        base = "focus-name/"
        digest = hashlib.sha256(z.read(base + "SHA256SUMS")).hexdigest()
        assert (
            digest == "b0dad240e8b1fdc9bfac0a8c927569ff1c6b229df3d4e92ad9e0e9f80c926707"
        )
        assert (
            z.read(base + "README.md") == (ROOT / "midrange/START-NAME.md").read_bytes()
        )
        assert b"--begin-function" in z.read(base + "ask_name.py")
        assert b"--begin-function" not in z.read(base + "ask9.py")
        assert (
            z.read(base + "swift/rake_swift/name_prefill.py")
            == (ROOT / "midrange/name_prefill.py").read_bytes()
        )
        assert z.testzip() is None
    archive, repeated = focus / "focus-fast.zip", focus / "fast-again.zip"
    print(run("scripts/export_long.py", archive, "--focus-fast").strip(), flush=True)
    run("scripts/export_long.py", repeated, "--focus-fast")
    same(archive, repeated)
    with ZipFile(archive) as z:
        base = "focus-fast/"
        digest = hashlib.sha256(z.read(base + "SHA256SUMS")).hexdigest()
        assert (
            digest
            == json.loads((ROOT / "midrange/snapshots/manifests.json").read_text())[
                "focus-fast"
            ]
        )
        assert z.read(base + "README.md") == (ROOT / "midrange/FAST.md").read_bytes()
        assert b'data["fast_edit"]=True' in z.read(base + "serve.sh")
        assert b"width in (7, 13)" in z.read(
            base + "swift/rake_swift/source_proposals.py"
        )
        assert b"--source-drafts" in z.read(base + "ask9.py")
        assert z.testzip() is None
    ready, second = focus / "focus-ready.zip", focus / "ready-again.zip"
    print(run("scripts/export_long.py", ready, "--focus-ready").strip(), flush=True)
    run("scripts/export_long.py", second, "--focus-ready")
    same(ready, second)
    with ZipFile(ready) as newer, ZipFile(archive) as baseline:
        prefix = "focus-ready/"
        hashes = json.loads((ROOT / "midrange/snapshots/manifests.json").read_text())
        assert (
            hashlib.sha256(newer.read(prefix + "SHA256SUMS")).hexdigest()
            == hashes["focus-ready"]
        )
        assert b"--preload" in newer.read(prefix + "ask9.py")
        assert b"Preload" in newer.read(prefix + "preload9.py")
        for name in baseline.namelist():
            short = name.removeprefix("focus-fast/")
            if short not in {"README.md", "SHA256SUMS", "ask9.py"}:
                assert baseline.read(name) == newer.read(prefix + short)
        assert newer.testzip() is None
    for variant, change in (
        ("pool90", "swift/launch.sh"),
        ("laststep", "swift/rake_swift/active_files.py"),
        ("prior90", "swift/launch.sh"),
    ):
        path = focus / (variant + ".zip")
        run("scripts/export_long.py", path, "--" + variant)
        prefix = variant + "/"
        with ZipFile(ready) as a, ZipFile(path) as b:
            assert b.testzip() is None
            assert sorted(
                k.removeprefix("focus-ready/") for k in a.namelist()
            ) == sorted(k.removeprefix(prefix) for k in b.namelist())
            records = {
                name: digest
                for digest, name in (
                    line.split("  ", 1)
                    for line in b.read(prefix + "SHA256SUMS").decode().splitlines()
                )
            }
            assert set(records) == {k.removeprefix(prefix) for k in b.namelist()} - {
                "SHA256SUMS"
            }
            assert all(
                hashlib.sha256(b.read(prefix + k)).hexdigest() == d
                for k, d in records.items()
            )
            assert (
                b.read(prefix + "README.md")
                == (ROOT / "midrange" / (variant.upper() + ".md")).read_bytes()
            )
            assert ("~/qwen35/" + variant).encode() in b.read(prefix + "FAST.md")
            changes = [change]
            if variant == "prior90":
                changes.extend(("ask9.py", "swift/rake_swift/active_files.py"))
            original = a.read("focus-ready/SHA256SUMS")
            for path_name in changes:
                old = hashlib.sha256(a.read("focus-ready/" + path_name)).hexdigest()
                assert original.count(old.encode()) == 1
                original = original.replace(old.encode(), records[path_name].encode())
            assert hashlib.sha256(original).hexdigest() == hashes[variant]
            for name in a.namelist():
                short = name.removeprefix("focus-ready/")
                if short in ("SHA256SUMS", "README.md"):
                    continue
                expected = a.read(name)
                if short == "FAST.md":
                    expected = expected.replace(b"focus-fast", variant.encode())
                if variant == "prior90" and short in changes[1:]:
                    code = b.read(prefix + short)
                    assert b"rake_turn_tail" in code
                    if short.endswith("active_files.py"):
                        assert b"point = stable_turn(request)" in code
                        assert b"size - len(marker)" in code
                        assert b"<= 73728" in code
                    continue
                if short == change:
                    if variant == "laststep":
                        code = b.read(prefix + change)
                        assert (
                            b"request.num_prompt_tokens - total_computed_tokens > 0"
                            in code
                        )
                        assert b"Final prefill refresh" in code
                        assert (
                            b"request.num_prompt_tokens - total_computed_tokens >= 1024"
                            in expected
                        )
                        continue
                    assert expected.count(b"RAKE_GPU_FRACTION=0.88") == 1
                    expected = expected.replace(
                        b"RAKE_GPU_FRACTION=0.88", b"RAKE_GPU_FRACTION=0.90"
                    )
                assert expected == b.read(prefix + short)
    # The public default must reproduce the tested worker, including the
    # priority change in the final prefill chunk verified above.
    default = focus / "default.zip"
    run("scripts/export_long.py", default)
    same(default, focus / "laststep.zip")
    help_text = run("scripts/export_long.py", "--help")
    assert "--focus8" in help_text and "laststep" in help_text
    assert "--focus-fast" not in help_text and "VARIANTS.md" in help_text
    with ZipFile(default) as z:
        client = z.read("laststep/ask9.py")
        for option in (b"--preload", b"--keep-file", b"--source-drafts"):
            assert option in client
        backend = "laststep/swift/rake_swift/"
        mixed = z.read(backend + "mixed.py")
        assert b"flash_attn_varlen_func" in mixed and b"TritonAttentionImpl" in mixed
        assert backend + "page_copy.py" in z.namelist()
        assert b"RAKE_GPU_FRACTION=0.88" in z.read("laststep/swift/launch.sh")
    run("scripts/index.py", "--out", tmp / "index.html")
    same(tmp / "index.html", ROOT / "index.html")
    # Check every measured runtime byte, including the new prefill module.
    for chat in ("return91", "turn91"):
        archive = focus / (chat + ".zip")
        again = focus / (chat + "-repeat.zip")
        run("scripts/export_long.py", archive, "--" + chat)
        run("scripts/export_long.py", again, "--" + chat)
        same(archive, again)
        measured = focus / ("worker-" + chat)
        run("midrange/profile_builder.py", measured, "--profile", chat)
        assert (
            hashlib.sha256((measured / "SHA256SUMS").read_bytes()).hexdigest()
            == hashes[chat]
        )
        with ZipFile(archive) as checked:
            assert checked.testzip() is None
            prefix = chat + "/"
            manifest = checked.read(prefix + "SHA256SUMS").decode().splitlines()
            receipt = {k: v for v, k in (entry.split("  ", 1) for entry in manifest)}
            assert len(receipt) == len(manifest)
            assert sorted(checked.namelist()) == sorted(
                prefix + k for k in [*receipt, "SHA256SUMS"]
            )
            assert set(receipt) == {
                p.relative_to(measured).as_posix()
                for p in measured.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS"
            }
            for filename, digest in receipt.items():
                data = checked.read(prefix + filename)
                assert hashlib.sha256(data).hexdigest() == digest
                expected = (measured / filename).read_bytes()
                if filename == "README.md":
                    expected = (ROOT / "midrange" / (chat.upper() + ".md")).read_bytes()
                elif filename == "FAST.md":
                    expected = expected.replace(b"focus-fast", chat.encode())
                assert data == expected, filename
    installed_receipts()
    print(run("scripts/check_findings.py"), end="", flush=True)
    guide = overview(ROOT, "1234567890abcdef")
    assert "1234567890</span>" in guide and "{{" not in guide
    payload = json.loads(guide.split("const measures=", 1)[1].splitlines()[0])
    assert payload["files"]["focus"]["65536"][3] == ["Late edit", 2255, 65535, 62208]
    assert payload["files"]["focus8"]["32768"][1][-3] == 104
    assert payload["drafts"]["65536"]["steady13"]["source_reloads"] == 0
    assert payload["drafts"]["65536"]["span13"]["source_reloads"] == 6
    assert set(payload["commands"]) == {"32768", "49152", "65536", "all"}
    assert set(payload["rotations"]) == set(payload["typing"]) | {"rotated"}
    assert set(payload["indexes"]) == set(payload["typing"])
    for key in ("orders", "joined"):
        assert set(payload[key]) == set(payload["typing"])
        for layouts in payload[key].values():
            assert len(layouts) == 2
            for layout in layouts:
                rows = [
                    r for phase in ("before", "edits", "restore") for r in layout[phase]
                ]
                assert len(rows) == 15 and layout["seconds"] > 0
                assert layout["correct"] == sum(r["correct"] for r in rows)
                assert sum(r["planned"] for r in rows) == 9
                for row in rows:
                    assert (
                        0 < row["percent"] < 100
                        and row["first"] > 0
                        and row["hit"] >= 0
                    )
                for old, changed, restored in zip(
                    layout["before"], layout["edits"], layout["restore"], strict=True
                ):
                    assert (
                        old["expected"] == restored["expected"] != changed["expected"]
                    )
                    assert old["task"] == changed["task"] == restored["task"]
            for phase in ("before", "edits", "restore"):
                assert len(layouts[0][phase]) == 5
                for a, b in zip(*(x[phase] for x in layouts), strict=True):
                    for field in ("file", "task", "expected", "planned"):
                        assert a[field] == b[field]
    held = payload["orders"]["65536"][1]
    assert held["before"][2]["expected"] == "1536"
    assert held["before"][2]["reply"] == held["restore"][2]["reply"] == "359"
    for size in payload["orders"]:
        questions = payload["indexes"][size]
        assert len(questions) == 24 and sum(q["fresh"] for q in questions) == 12
        plain, located = payload["calls"][size], payload["questions"][size]
        assert len(plain) == len(located) == (22 if size == "32768" else 24)
        for a, b in zip(plain, located, strict=True):
            assert all(a[k] == b[k] for k in ("file", "fn", "want", "fresh"))
            assert len(a["answers"]) == 2 and len(b["answers"]) == 3
            assert a["answers"][0]["tokens"] == b["answers"][0]["tokens"]
            full, short, repeat = b["answers"]
            assert (
                short["tokens"] < full["tokens"] and short["tokens"] < repeat["tokens"]
            )
            assert all(
                t["time"] >= t["first"] > 0 and (not t["limit"] or not t["exact"])
                for t in a["answers"] + b["answers"]
            )
        for question in questions:
            assert question["fn"] and question["want"] and question["file"]
            answers = question["answers"]
            assert len(answers) == 3
            for answer in answers:
                assert answer["first"] > 0 and answer["tokens"] >= answers[0]["tokens"]
    for size, (baseline, larger, late) in payload["rotations"].items():
        assert baseline["tokens"] == late["tokens"] and baseline["peak"] == late["peak"]
        assert len(late["entries"]) == 16
        assert (
            baseline["tokens"] < larger["tokens"] and baseline["peak"] < larger["peak"]
        )
        assert len(baseline["entries"]) == len(larger["entries"]) == 16
        for i, (a, b, c) in enumerate(
            zip(baseline["entries"], larger["entries"], late["entries"], strict=True)
        ):
            for k in ("id", "task", "question", "reply", "want", "exact", "slot"):
                assert a[k] == b[k] == c[k]
            for turn in (a, b, c):
                assert turn["exact"] in (0, 1) and turn["slot"] in ("A", "B")
                assert 0 < turn["first"] <= 1000 * turn["seconds"] + 1
                assert turn["reused"] >= 0 and (i > 1 or not turn["reused"])
        assert sum(r["reused"] == 0 for r in baseline["entries"][2:]) == (
            3 if size in ("65536", "rotated") else 0
        )
        for worker in (larger, late):
            assert all(t["reused"] for t in worker["entries"][2:])
    timelines = payload["histories"]
    assert len(timelines) == 34
    for j in range(9):
        cumulative = 0
        for i, turn in enumerate(timelines):
            event = turn["trials"][j]
            assert len(turn["trials"]) == 9
            assert turn["replies"][str(event["answer"])].strip()
            assert len(turn["boundary"]) == (0 if i < 2 else 2)
            if j >= 6:
                assert event["context"] == turn["trials"][1]["context"]
                assert event["input"] == turn["trials"][1]["input"]
            for key in ("context", "answer"):
                assert 0 <= event[key] <= j
                assert turn["trials"][event[key]][key] == event[key]
            assert turn["log"] in ("A", "B") and (turn["kind"] == "open") == (i < 2)
            assert (event["correct"] is None) == (turn["kind"] == "write")
            assert 0 <= event["reused"] < event["input"] and (
                i >= 2 or not event["reused"]
            )
            assert 0 < event["first"] <= 1000 * event["seconds"] + 1
            cumulative += event["seconds"]
            assert abs(event["total"] - cumulative) < 1e-6
        assert sum(t["trials"][j]["correct"] is not None for t in timelines) == 18
    assert [
        i for i, t in enumerate(timelines, 1) if i > 2 and not t["trials"][1]["reused"]
    ] == [29, 33]
    key_turn = timelines[32]
    sample = [key_turn["replies"][str(x["answer"])] for x in key_turn["trials"][4:6]]
    assert len(os.path.commonprefix(sample)) == 183
    before, after = timelines[32]["boundary"]
    assert before["previous"] == after["previous"] == 28
    assert before["common"] == after["common"] == 69950
    assert before["found"] == 69952 and after["found"] == 68992
    assert all(t["trials"][5]["reused"] for t in timelines[2:])
    for size, measurements in payload["typing"].items():
        assert size in {"32768", "49152", "65536"}
        assert set(measurements) == {"0", "10", "38"}
        for delay, record in measurements.items():
            assert 0 <= record["reused"] <= record["size"]
            assert 0 <= record["exact"] <= 2
            assert record["status"] == ("completed" if int(delay) else "skipped")
            for seconds, ms in zip(record["elapsed"], record["wait"], strict=True):
                assert 0 < ms <= 1000 * (seconds - int(delay) + 0.01)
    for b, trials in payload["commands"].items():
        assert set(trials) == {"7", "13"}
        for row in trials.values():
            assert row["pairs"] == (36 if b == "all" else 12)
            for role in ("neural", "source"):
                assert row[f"{role}_load_s"] > 0 and row[f"{role}_command_s"] > 0
    thirteen = payload["commands"]["all"]["13"]
    assert (thirteen["same_reply"], thirteen["same_reuse"]) == (35, 28)
    assert (thirteen["neural_correct"], thirteen["source_correct"]) == (22, 22)
    assert round(thirteen["source_command_s"], 2) == 37.25
    assert round(thirteen["neural_command_s"], 2) == 53.57
    aligned = payload["alignments"]
    assert len(aligned) == 16
    assert {(r["offset"], r["log"]) for r in aligned} == {
        (k, log) for k in (0, 1, 2, 3, 4, 5, 32, 63) for log in ("A", "B")
    }
    for i, r in enumerate(aligned, 5):
        assert r["turn"] == i and r["matched"]
        assert len(r["runs"]) == len(aligned[0]["runs"]) >= 2
        for j, row in enumerate(r["runs"]):
            assert row["before"] == row["common"] + 4
            assert row["remainder"] == row["before"] % 64 == r["offset"]
            assert 0 <= row["reused"] < row["common"]
            assert row["first_ms"] > 0 and row["correct"] == 1
            if j >= 2:
                assert row["found"] <= row["target"] < row["common"]
    assert [r["turn"] for r in aligned if not r["runs"][0]["reused"]] == [
        7,
        10,
        11,
        15,
        16,
    ]
    assert all(r["runs"][1]["reused"] for r in aligned)
    streams = payload["switches"]
    assert [s["name"] for s in streams] == ["return90", "return91", "turn91"]
    for stream in streams:
        assert 0 < stream["peak"] < 12288
        assert 0 <= stream["correct"] <= 6
        assert len(stream["waits"]) == len(stream["hits"]) == 6
        assert min(stream["waits"]) > 0
        assert all(x >= 0 and x % 64 == 0 for x in stream["hits"])
        assert 0 < sum(stream["waits"]) <= 1000 * stream["seconds"] + 6
    assert set(payload) == {
        "switches",
        "histories",
        "alignments",
        "joined",
        "calls",
        "questions",
        "orders",
        "indexes",
        "rotations",
        "typing",
        "commands",
        "drafts",
        "files",
        "project",
        "edit",
        "chat",
        "name",
        "file49",
        "file65",
        "mixed",
        "bothLarge",
    }
    assert payload["mixed"] == [[97.122, 192.765], [97.167, 194.841]]
    assert [[round(t, 3) for t in clock] for clock in payload["bothLarge"]] == [
        [529.959, 792.313],
        [205.926, 388.091],
    ]
    for k in ("file49", "file65", "bothLarge"):
        for regime in range(2):
            assert 0 < payload[k][1][regime] < payload[k][0][regime]
        assert all(a < b for a, b in payload[k])
    assert payload["chat"]["pairs"] == 24
    assert payload["name"]["begun_exact"] == 43
    assert payload["project"][1][0] < payload["project"][0][0]
    assert payload["edit"][1][0] < payload["edit"][0][0]
    print(
        "Midrange measurements, viewer, kit overview and file clients match.",
        flush=True,
    )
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
    run("explorer/returns.py", "--out", tmp / "returns.svg")
    same(tmp / "returns.svg", ROOT / "explorer/returns.svg")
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
        ("revisions", "06-changing-files"),
        ("starts", "07-python-completions"),
        ("layout", "08-project-layout"),
        ("turns", "09-chat-checkpoints"),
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
