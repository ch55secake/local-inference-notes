"""Fetch just two pinned files into a new, private GPU-host directory."""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path

REPO = "blake-lucas/Qwen3.5-4B-DFlash-W4A16-MSE-G32-BF16-QKV"
REVISION = "81fa9f91aac86fb7e83802824ba882c5f579b003"
FILES = {
    "config.json": (
        2796,
        "81386ef531535483fae3767f3e3b4d59d0c45e59cf4e65c4a8ed4fba8fe5cfcb",
    ),
    "model.safetensors": (
        492590640,
        "443b4c65d4f176ee54ede30a42035515bd169b2a932b64de8a3db2b7ed9e5963",
    ),
}
MIB = 2**20


def metadata(folder):
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or {p.name for p in folder.iterdir()} != set(FILES)
    ):
        raise ValueError("Expected only the original configuration and tensor file")
    for file, (size, _) in FILES.items():
        p = folder / file
        if not p.is_file() or p.is_symlink() or p.stat().st_size != size:
            raise ValueError("Check file sizes and types")
    config = json.loads((folder / "config.json").read_text())
    if (
        config["architectures"] != ["DFlashDraftModel"]
        or config["model_type"] != "qwen3"
        or config["vocab_size"] != 248320
        or config["hidden_size"] != 2560
        or config["num_hidden_layers"] != 6
        or config["dflash_config"]["mask_token_id"] != 248077
        or config["dflash_config"]["target_layer_ids"] != [1, 5, 9, 13, 17, 21, 25, 29]
        or config["quantization_config"]["quant_method"] != "compressed-tensors"
    ):
        raise ValueError("Unrecognized DFlash configuration")
    with (folder / "model.safetensors").open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 2 * MIB:
            raise ValueError("Unexpected header size")
        fields = json.loads(f.read(n))
    fields.pop("__metadata__", None)
    return inspect(fields)


def inspect(fields):
    if not fields or any(
        re.search(r"lm_head|embed_tokens|mask_hidden|d2t|t2d", name) for name in fields
    ):
        raise ValueError("Expected a draft without independent vocabulary weights")
    if not any("weight_packed" in name for name in fields):
        raise ValueError("Expected packed INT4 draft matrices")
    return {
        "tensors": len(fields),
        "packed": sum("weight_packed" in name for name in fields),
    }


def verify(folder):
    info = metadata(folder)
    for key, (_, digest) in FILES.items():
        with (folder / key).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Digest mismatch for " + key)
    return info


def fetch(path, rate):
    path.mkdir(mode=0o700)
    if shutil.disk_usage(path).free < 4 * 1024 * MIB:
        raise OSError("Less than 4 GiB free")
    for key, (size, digest) in FILES.items():
        # No Hub token, model code, external environment, pickle or weight index.
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{key}"
        h = hashlib.sha256()
        written = 0
        start = time.monotonic()
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            (path / key).open("xb") as f,
        ):
            if not response.geturl().startswith("https://"):
                raise ValueError("Expected a TLS download")
            while block := response.read(512 * 1024):
                written += len(block)
                if written > size:
                    raise ValueError("File exceeds pinned length")
                h.update(block)
                f.write(block)
                if written % (64 * MIB) == 0:
                    print(key, written // MIB, "MiB", flush=True)
                delay = written / (rate * MIB) - (time.monotonic() - start)
                if delay > 0:
                    time.sleep(delay)
        if written != size or h.hexdigest() != digest:
            raise ValueError("Size or SHA-256 mismatch for " + key)
        print(key, written, "bytes verified", flush=True)
    print("Draft header", metadata(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--rate-mib", type=int, choices=range(1, 21), default=4)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if (
        sys.platform != "linux"
        or not Path("/dev/nvidia0").exists()
        or os.geteuid() == 0
    ):
        parser.error("Run only on the prepared Linux GPU host as an ordinary user")
    os.umask(0o077)
    if args.verify:
        print(verify(args.folder))
    else:
        fetch(args.folder, args.rate_mib)
