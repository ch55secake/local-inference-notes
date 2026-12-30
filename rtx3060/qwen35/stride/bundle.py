"""Package a portable replay with a checked manifest. No engine files or credentials."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEST = "rake-drafts"
WARM = ROOT / "warm"


def contents():
    items = [
        WARM / p
        for p in (
            "SOURCES.md",
            "models.json",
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
            "data/wsstrict.jsonl",
            "data/wsblind.jsonl",
            "data/wsfix.jsonl",
            "data/wsfive.jsonl",
        )
    ]
    items.extend(
        p
        for p in (WARM / "install").rglob("*")
        if p.is_file()
        and not any(
            s.startswith(".") or s == "__pycache__" for s in p.relative_to(WARM).parts
        )
        and p.suffix in {".py", ".sh", ".txt", ".md", ".json", ""}
    )
    items.extend(
        HERE / p
        for p in (
            "README.md",
            "CHAT.md",
            "SOURCES.md",
            "addon.py",
            "PLAN.md",
            "REPLAY.md",
            "analyse.py",
            "bench.py",
            "stage.py",
            "window.py",
            "options.py",
            "lengths.py",
            "concurrent_chat.py",
            "frontier.py",
            "baseline.py",
            "combined.py",
            "edits.py",
            "audit.py",
            "test_stride.py",
            "capture.py",
            "client_check.py",
            "startup_read.py",
            "viewer.py",
            "bundle.py",
            "start.sh",
            "measure.sh",
            "cases.json",
            "contrast.json",
            "fiction.json",
            "patches.json",
            "placement.py",
            "placement.json",
            "position_report.py",
            "position.csv",
            "data/position.trace",
            "data/position.gpu",
            "updates.json",
            "fresh.json",
            "protocol.json",
            "reader.template",
            "compare.html",
            "summary.csv",
            "measurements.csv",
            "gpu.csv",
            "phases.csv",
            "warmup.csv",
            "frontier.csv",
            "baseline.csv",
            "combined.csv",
            "repeat.csv",
            "lengths.csv",
            "data/prefill.trace",
            "data/client.trace",
            "data/edits-cli.trace",
            "edits-cli.csv",
            "client.csv",
            "data/prefill.gpu",
            "data/concurrent.trace",
            "data/concurrent.gpu",
            "data/concurrentback.gpu",
            "data/concurrentback.trace",
            "concurrent.csv",
            "data/look.startup",
            "data/look.startup-gpu",
            "data/look.warm",
            "data/large.warm",
            "data/large.startup",
            "data/large.startup-gpu",
        )
    )
    for run in json.loads((HERE / "protocol.json").read_text()):
        if not re.fullmatch("[a-z0-9_-]+", run):
            raise ValueError("Unexpected run name")
        for ext in (".jsonl", ".gpu"):
            items.append(HERE / "data" / (run + ext))
    if len(set(items)) != len(items):
        raise ValueError("Duplicate input")
    for p in sorted(items):
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(ROOT):
            raise ValueError(p.name)
        data = p.read_bytes()
        if (p.parent.name == "data" or p.suffix in {".html", ".csv"}) and re.search(
            rb'(?i)(?:[a-z-]+\.local[" ]|"key":|"password":|"api_key":|bearer |authorization:|BEGIN (?:[A-Z]+ )?PRIVATE KEY|ssh-rsa |/Users/|/home/|/var/tmp/|\.venv/|/private/tmp/|\.caelum/)',
            data,
        ):
            raise ValueError("Unexpected private path or credential field in " + p.name)
        yield p.relative_to(ROOT), data


def verify(folder):
    for args in (
        ("-m", "unittest", "test_stride"),
        ("frontier.py",),
        ("audit.py",),
        ("baseline.py",),
        ("client_check.py",),
        ("position_report.py",),
        ("startup_read.py",),
        ("lengths.py",),
        ("concurrent_chat.py",),
        ("analyse.py",),
        ("combined.py",),
        ("viewer.py",),
    ):
        subprocess.run(
            [sys.executable, "-SB", *args],
            cwd=folder,
            check=True,
            stdout=subprocess.DEVNULL,
        )


def main():
    files = dict(contents())
    files[Path("SHA256SUMS")] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k.as_posix()}\n" for k, v in files.items()
    ).encode()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        output = Path(tmp) / (DEST + ".zip")
        with zipfile.ZipFile(output, "w") as archive:
            for k, v in files.items():
                info = zipfile.ZipInfo(
                    (Path(DEST) / k).as_posix(), (2026, 12, 30, 0, 0, 0)
                )
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                archive.writestr(
                    info, v, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )
        with zipfile.ZipFile(output) as z:
            if z.testzip() is not None:
                raise ValueError("Invalid ZIP")
            z.extractall(tmp)
        root = Path(tmp) / DEST
        verify(root / "stride")
        for k, v in files.items():
            if (root / k).read_bytes() != v:
                raise ValueError("Replay changed " + str(k))
        output.replace(HERE / output.name)
        print(len(files), "files verified in", output.name)


if __name__ == "__main__":
    main()
