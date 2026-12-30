#!/bin/bash
# Manually launch the loopback-only, one-GPU profile for editing source files.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
model_dir=${1:-"$PWD/models/q4"}
run_name=${2:-interactive}
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
if [[ -f "$run_name.pid" ]] && kill -0 "$(cat "$run_name.pid")" 2>/dev/null; then
    echo "A process is already using this run name." >&2
    exit 1
fi
test -f "$model_dir/config.json" || { echo "Stage the weights first with bash prepare.sh q4 $model_dir" >&2; exit 1; }
export RAKE_GPU_FRACTION=0.60
exec bash serve.sh "$run_name" "$model_dir" \
    --enable-prefix-caching --enable-prompt-tokens-details \
    --max-num-seqs 4 --max-num-batched-tokens 8192 --performance-mode interactivity \
    --speculative-config '{"method":"ngram","num_speculative_tokens":12,"prompt_lookup_min":3,"prompt_lookup_max":8}'
