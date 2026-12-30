#!/bin/bash
# Launched inside the short-lived memory scope started by chat9.sh.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ $# != 2 || ! $1 =~ ^[a-zA-Z0-9_-]+$ || ! $2 =~ ^swift4?$ ]];then
    echo 'Use bash chat9.sh NAME swift or bash chat9.sh NAME swift4.' >&2
    exit 2
fi
tag=$1
export RAKE_PROFILE="$2" RAKE_STEADY=1
if [[ -e "$tag.pid" || -e "$tag.local" ]]; then
    echo "Use a fresh name or stop the existing server first." >&2
    exit 1
fi
if [[ "$RAKE_PROFILE" == swift4 ]];then
    weights="$PWD/models/q35-4b"
    export RAKE_GPU_FRACTION=0.55
else
    weights="$PWD/models/q35-9b"
    export RAKE_GPU_FRACTION=0.76
fi
for name in config.json tokenizer.json chat_template.jinja model.safetensors.index.json;do
    if [[ ! -s "$weights/$name" ]];then
        echo "Missing $weights/$name" >&2
        exit 1
    fi
done
export VLLM_CACHE_ROOT="$(realpath "$PWD/engine-cache")/vllm" VLLM_CONFIG_ROOT="$PWD/config"
export XDG_CONFIG_HOME="$PWD/config" PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/work/torch_ext" NUMBA_CACHE_DIR="$PWD/work/numba"
export PYTHONPATH="$PWD/swift"
steps=${P_STEPS:-6}
scale=${P_SCALE:-0.8}
[[ "$steps" =~ ^[2-8]$ && "$scale" =~ ^(0[.][1-9][0-9]?|1[.]0)$ ]]
spec=$(printf '{"method":"mtp","num_speculative_tokens":%d,"draft_sample_method":"probabilistic","rejection_sample_method":"block","draft_temperature_scale":%s}' "$steps" "$scale")
options=(--max-num-seqs 4 --max-num-batched-tokens 4096 --performance-mode interactivity
    --language-model-only --reasoning-parser qwen3
    --no-enable-extensible-kv-cache --kernel-config '{"enable_jit_warmup":false}'
    --compilation-config '{"prefill_cudagraph_capture_token_sizes":[16,20,24,32,40,48,56,64,80,96,112,128],"decode_cudagraph_capture_request_sizes":[1,2,3,4]}'
    --default-chat-template-kwargs '{"enable_thinking":false}'
    --speculative-config "$spec")
if [[ ${P_HINT:-0} == 1 ]];then
    python3 -SB swift/prefetch.py "$$" &
fi
# Only read ahead when the host has enough available memory.
if [[ ${RAKE_READAHEAD:-0} == 1 ]]; then
    python3 -ISB swift/read_ahead.py "$weights" "$$" 4608 &
fi
# Keep the short-lived socket and compiler scratch files off the SSD.
# Only use a memory filesystem when it is writable and supports execution.
work="$PWD/work"
mkdir -p "$work"
if [[ -d /dev/shm && -w /dev/shm ]] && awk '$2=="/dev/shm" && $3=="tmpfs" && $4!~/(^|,)noexec(,|$)/{yes=1} END{exit !yes}' /proc/mounts &&
   [[ $(df -Pk /dev/shm | awk 'END {print $4}') -ge 262144 ]];then
    work=/dev/shm
fi
runtime=$(mktemp -d "$work/qchat-$UID.XXXXXXXX")
export TEMP_RUNTIME="$runtime"
cleanup() {
    python3 -ISB - "$runtime" <<'PY_CLEAN'
from pathlib import Path
import os,re,shutil,sys
p=Path(sys.argv[1])
if p.parent in (Path("/dev/shm"),Path.cwd() / "work") and re.fullmatch(rf"qchat-{os.getuid()}[.][a-zA-Z0-9]{{8}}",p.name) and not p.is_symlink() and p.stat().st_uid==os.getuid():
    shutil.rmtree(p)
PY_CLEAN
}
trap cleanup EXIT
bash serve.sh "$tag" "$weights" "${options[@]}"
