#!/bin/bash
# Text-only profiles for the 12 GiB RTX 3060. Keep each local key private.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# != 3 || ! $1 =~ ^(4b|9b)$ || ! $2 =~ ^(plain|mtp[123]|shared[12])$ || ! $3 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Usage: bash quick.sh {4b|9b} {plain|mtp1|mtp2|mtp3|shared1|shared2} RUN_NAME" >&2
    exit 2
fi
size=$1
mode=$2
tag=$3
if [[ -e "$tag.pid" || -e "$tag.local" ]]; then
    echo 'Use a fresh name or stop the existing server first.' >&2
    exit 1
fi
weights="$PWD/models/q35-$size"
test -s "$weights/config.json"
test -s "$weights/tokenizer.json"
test -s "$weights/chat_template.jinja"
test -s "$weights/model.safetensors.index.json"
if [[ $size == 4b ]]; then
    export RAKE_GPU_FRACTION="${RAKE_GPU_FRACTION:-0.60}"
else
    export RAKE_GPU_FRACTION="${RAKE_GPU_FRACTION:-0.87}"
fi
flags=(--max-num-seqs 4 --max-num-batched-tokens 8192 --performance-mode interactivity
       --language-model-only --reasoning-parser qwen3
       --default-chat-template-kwargs '{"enable_thinking":false}')
if [[ $mode == shared* ]]; then
    [[ $size == 9b ]] || { echo 'The shared loader is only for 9B.' >&2; exit 2; }
    mkdir -p work
    plugin=$(mktemp -d "$PWD/work/shared.XXXXXXXX")
    meta="$plugin/rake_shared-0.1.dist-info"
    mkdir "$meta"
    printf '%s\n' 'Metadata-Version: 2.1' 'Name: rake-shared' 'Version: 0.1' >"$meta/METADATA"
    printf '%s\n' '[vllm.general_plugins]' 'rake_shared = shared_mtp:register' >"$meta/entry_points.txt"
    cp shared_mtp.py "$plugin/"
    export PYTHONPATH="$plugin"
    mode=mtp${mode#shared}
fi
if [[ $mode != plain ]]; then
    flags+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${mode#mtp}}")
fi
export VLLM_CACHE_ROOT="$PWD/engine-cache/vllm" VLLM_CONFIG_ROOT="$PWD/config"
export XDG_CONFIG_HOME="$PWD/config" PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/work/torch_ext" NUMBA_CACHE_DIR="$PWD/work/numba"
exec bash serve.sh "$tag" "$weights" "${flags[@]}"
