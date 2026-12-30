"""Inventory immutable checkpoint metadata without requesting any tensor file."""

import argparse
import concurrent.futures
import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GIB = 2**30


def get_json(path):
    url = "https://huggingface.co/" + path
    with urllib.request.urlopen(url, timeout=45) as response:
        return json.load(response)


def part(key):
    if key.startswith(("model.visual.", "visual.", "vision_tower.")):
        return "vision"
    if key.startswith("mtp."):
        return "mtp"
    if ".ple." in key or "ngram_embedding" in key:
        return "ple"
    if key.startswith(("model.language_model.", "lm_head.", "model.layers.")):
        return "text"
    return "other"


def inventory(item):
    repo, rev = item
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(
        "[a-f0-9]{40}", rev
    ):
        raise ValueError("Invalid revision")
    api = get_json(f"api/models/{repo}/revision/{rev}?blobs=true")
    assert api["sha"] == rev
    files = {
        f["rfilename"]: f["size"]
        for f in api["siblings"]
        if f["rfilename"].endswith(".safetensors")
    }
    if not files:
        raise ValueError("No safetensors files")
    index = get_json(f"{repo}/resolve/{rev}/model.safetensors.index.json")
    keys = defaultdict(lambda: defaultdict(int))
    for key, name in index["weight_map"].items():
        keys[name][part(key)] += 1
    if files.keys() != keys.keys():
        raise ValueError(f"Unmapped shards in {repo}: {files.keys() ^ keys.keys()}")
    return {
        "repo": repo,
        "revision": rev,
        "declared_bytes": index.get("metadata", {}).get("total_size"),
        "files": {
            name: {"bytes": size, "parts": dict(sorted(keys[name].items()))}
            for name, size in sorted(files.items())
        },
    }


def table(rows):
    print(
        "Checkpoint                                              GiB     text-only shards    shards"
    )
    for row in rows:
        files = list(row["files"].values())
        total = sum(f["bytes"] for f in files)
        pure = sum(f["bytes"] for f in files if set(f["parts"]) == {"text"})
        print(
            f"{row['repo']:<54} {total / GIB:6.2f} {pure / GIB:19.2f} {len(files):8d}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Fetch the listed revisions from Hugging Face. Metadata only.",
    )
    args = parser.parse_args()
    out = HERE / "catalogue.json"
    if args.refresh:
        revisions = json.loads((HERE / "revisions.json").read_text())
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            data = list(pool.map(inventory, revisions.items()))
        out.write_text(json.dumps(data, indent=2) + "\n")
    table(json.loads(out.read_text()))
