#!/bin/bash
# Foreground server for single-user Python generation with EAGLE-3.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
run_name=$1
k=$2
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ && "$k" =~ ^[1-9][0-9]?$ ]]
if [[ -f "$run_name.pid" ]] && kill -0 "$(cat "$run_name.pid")" 2>/dev/null; then
    echo "A process is already using this run name." >&2
    exit 1
fi
test -s models/q4/config.json && test -s models/eagle/config.json || { echo "Stage q4 and eagle first." >&2; exit 1; }
config=$(python3 -ISB -c 'import json,sys,pathlib; print(json.dumps({"method":"eagle3","model":str(pathlib.Path("models/eagle").resolve()),"num_speculative_tokens":int(sys.argv[1])}))' "$k")
exec bash serve.sh "$run_name" "$PWD/models/q4" --max-num-seqs 4 --max-num-batched-tokens 8192 \
    --performance-mode interactivity --speculative-config "$config"
