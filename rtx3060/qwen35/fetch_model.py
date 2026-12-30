"""Download only inert model data pinned to a specific public revision."""

import argparse
import hashlib
import json
import os
import re
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import quote

parser = argparse.ArgumentParser()
parser.add_argument("repo")
parser.add_argument("revision")
parser.add_argument("path", type=Path)
a = parser.parse_args()
assert re.fullmatch(r"[\w.-]+/[\w.-]+", a.repo) and re.fullmatch(
    "[0-9a-f]{40}", a.revision
)
url = (
    "https://huggingface.co/api/models/"
    + a.repo
    + "/revision/"
    + a.revision
    + "?blobs=true"
)
d = json.load(urllib.request.urlopen(url, timeout=24))
assert d["sha"] == a.revision and not d["gated"]
assets = [
    x
    for x in d["siblings"]
    if re.fullmatch(
        r"(?:config\.json|generation_config\.json|(?:video_)?preprocessor_config\.json|model(?:-\d+-of-\d+)?\.safetensors(?:\.index\.json)?|tokenizer(?:_config)?\.json|special_tokens_map\.json|vocab\.json|merges\.txt|chat_template\.jinja|added_tokens\.json|tokenizer\.model|LICENSE(?:\.[\w]+)?)",
        x["rfilename"],
    )
]
total = sum(x["size"] for x in assets)
assert any(i["rfilename"].endswith(".safetensors") for i in assets)
target = a.path
target.mkdir(exist_ok=True, parents=True, mode=0o700)
assert not target.is_symlink() and target.stat().st_uid == os.getuid()
print(a.repo, a.revision, round(total / 1e6), "MB", flush=True)
for i in assets:
    fname = i["rfilename"]
    file = target / fname
    oid = i.get("lfs", {}).get("sha256", i.get("blobId"))
    assert oid
    if file.exists() and file.stat().st_size == i["size"]:
        partial = file
    else:
        partial = file.with_suffix(file.suffix + ".part")
        margin = (
            6_000_000_000 if not str(target).startswith("/dev/shm/") else 1_800_000_000
        )
        assert shutil.disk_usage(target).free > i["size"] + margin
        url = (
            "https://huggingface.co/"
            + a.repo
            + "/resolve/"
            + a.revision
            + "/"
            + quote(fname)
        )
        with urllib.request.urlopen(url, timeout=120) as r, partial.open("wb") as out:
            shutil.copyfileobj(r, out, length=2**20)
    assert partial.stat().st_size == i["size"]
    h = (
        hashlib.sha256()
        if len(oid) == 64
        else hashlib.sha1(b"blob " + str(i["size"]).encode() + b"\0")
    )
    with partial.open("rb") as data:
        for block in iter(lambda: data.read(2**20), b""):
            h.update(block)
    assert h.hexdigest() == oid, fname
    if partial != file:
        partial.replace(file)
    print(file.name, i["size"], flush=True)
print("Weights and tokenizer verified.", flush=True)
