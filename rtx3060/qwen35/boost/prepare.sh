#!/bin/bash
# Manual model staging. Model files are local, inert and hash-checked.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
model=$1
dest=$2
read -r repo revision < <(python3 -ISB -c 'import json,sys; print(*json.load(open("models.json"))[sys.argv[1]])' "$model")
test -n "$repo"
test -n "$revision"
python3 -ISB fetch_model.py "$repo" "$revision" "$dest"
