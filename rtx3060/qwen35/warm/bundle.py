"""Build and verify a self-contained offline replay bundle."""

import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

BASE = Path("rake-sprint4")
TARGET = BASE.with_suffix(".zip")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    paths = [
        p
        for p in Path(".").iterdir()
        if p.is_file()
        and p.suffix in {".md", ".py", ".csv", ".html", ".sh", ".json", ".template"}
    ]
    for folder in ("install", "reference", "data", "pilots"):
        for p in Path(folder).rglob("*"):
            assert not p.is_symlink() and not p.name.startswith("."), p
            if p.is_file():
                paths.append(p)
    assert len(set(paths)) == len(paths)
    for p in paths:
        assert p.is_file() and not p.is_symlink()
        assert p.suffix not in {
            ".local",
            ".pid",
            ".log",
            ".pem",
            ".pyc",
            ".so",
            ".safetensors",
        }
        if p.suffix == ".py":
            ast.parse(p.read_text(), filename=str(p), feature_version=(3, 10))
        if p.suffix == ".json":
            json.loads(p.read_text())
        if p.suffix == ".sh":
            subprocess.run(["bash", "-n", str(p)], check=True)
        if p.parts[0] == "data":
            assert p.suffix in {
                ".json",
                ".report",
                ".cli",
                ".txt",
                ".jsonl",
                ".trace",
                ".meta",
                ".power",
                ".startup",
                ".startup-gpu",
                ".warm",
            }
            assert not re.search(
                rb'(?i)(?:[a-z-]+\.local[" ]|"key":|"password":|"api_key":|bearer |authorization:|BEGIN (?:[A-Z]+ )?PRIVATE KEY|ssh-rsa |/Users/|/home/|/var/tmp/|\.venv/|/private/tmp/|\.caelum/)',
                p.read_bytes(),
            ), p
    return sorted(paths)


def check(home):
    for args in (
        ["-m", "unittest", "test_profiles", "test_ready", "test_client", "test_report"],
        ["review.py"],
        ["evidence.py", "--full"],
    ):
        subprocess.run([sys.executable, "-SB", *args], cwd=home, check=True)


def main():
    assert Path.cwd() == Path(__file__).resolve().parent
    paths = collect()
    hashes = {p: digest(p) for p in paths}
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        dest = Path(tmp) / TARGET
        with zipfile.ZipFile(
            dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as out:

            def save(relative, content):
                info = zipfile.ZipInfo(
                    (BASE / relative).as_posix(), (2026, 12, 30, 0, 0, 0)
                )
                info.create_system = 3
                mode = 0o700 if relative.suffix == ".sh" else 0o600
                info.external_attr = (0o100000 | mode) << 16
                out.writestr(
                    info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )

            for p in paths:
                save(p, p.read_bytes())
            save(
                Path("SHA256SUMS"),
                "".join(f"{h}  {p.as_posix()}\n" for p, h in hashes.items()),
            )
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        home = Path(tmp) / BASE
        check(home)
        for p, h in hashes.items():
            assert digest(home / p) == h, f"Rebuild mismatch {p}"
        dest.replace(TARGET)
    print(len(paths), "files.", TARGET, TARGET.stat().st_size, "bytes.")
    print(digest(TARGET))


if __name__ == "__main__":
    main()
