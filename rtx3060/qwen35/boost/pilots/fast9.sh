#!/bin/bash
# Opt-in Qwen3.5-9B launch. For example, p3s32 proposes three tokens
# probabilistically from 32 Ki rows plus the special-token tail.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# != 3 || ! $1 =~ ^(4b|9b)$ || ! $3 =~ ^[a-zA-Z0-9_-]+$ || ! $2 =~ ^([gp])([1-8])s(0|4|8|12|16|24|32|48|64|96|128)$ ]]; then
    echo 'Usage: bash fast9.sh {4b|9b} {g|p}{1..8}s{0|4|8|12|16|24|32|48|64|96|128} RUN_NAME' >&2
    exit 2
fi
method=greedy
sampling=${BASH_REMATCH[1]}
steps=${BASH_REMATCH[2]}
rows=${BASH_REMATCH[3]}
if [[ $sampling == p ]]; then method=probabilistic; fi
tag=$3
if [[ -e "$tag.pid" || -e "$tag.local" ]]; then
    echo 'Use a fresh name or stop the existing server first.' >&2
    exit 1
fi
weights="$PWD/models/q35-$1"
for name in config.json tokenizer.json chat_template.jinja model.safetensors.index.json; do
    test -s "$weights/$name"
done
export RAKE_GPU_FRACTION="${RAKE_GPU_FRACTION:-0.87}"
export RAKE_DRAFT_ROWS=$((rows * 1024))
mkdir -p work
plugin=$(mktemp -d "$PWD/work/fast9.XXXXXXXX")
meta="$plugin/rake_fast-0.1.dist-info"
mkdir "$meta"
printf '%s\n' 'Metadata-Version: 2.1' 'Name: rake-fast' 'Version: 0.1' >"$meta/METADATA"
printf '%s\n' '[vllm.general_plugins]' 'rake_fast = fast_draft:register' >"$meta/entry_points.txt"
cp shared_mtp.py fast_draft.py draft_marlin.py overlap.py on_demand.py "$plugin/"
export PYTHONPATH="$plugin"
export VLLM_CACHE_ROOT="$PWD/engine-cache/vllm" VLLM_CONFIG_ROOT="$PWD/config"
export XDG_CONFIG_HOME="$PWD/config" PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="$PWD/work/torch_ext" NUMBA_CACHE_DIR="$PWD/work/numba"
verify=${RAKE_VERIFY:-standard}
case "$verify" in
    standard) ;;
    fly|block) [[ "$method" == probabilistic ]] || exit 2 ;;
    *) echo "Unknown verification method" >&2; exit 2 ;;
esac
spec=$(printf '{"method":"mtp","num_speculative_tokens":%d,"draft_sample_method":"%s","rejection_sample_method":"%s"}' "$steps" "$method" "$verify")
if [[ $verify == fly ]]; then
    window=${RAKE_WINDOW:-2}
    [[ "$window" =~ ^[1-6]$ && $window -lt $steps ]]
    spec="${spec%\}},\"fly_window_size\":$window}"
fi
if [[ -n ${RAKE_DT:-} ]]; then
    [[ "$RAKE_DT" =~ ^0\.[0-9]+$ ]]
    spec="${spec%\}},\"draft_temperature_scale\":$RAKE_DT}"
fi
options=()
if [[ ${RAKE_SIMPLE:-0} == 1 ]]; then
    options+=(--no-enable-extensible-kv-cache --kernel-config '{"enable_jit_warmup":false}')
fi
if [[ ${RAKE_GRAPH:-0} == 1 ]]; then
    k=$((steps + 1))
    options+=(--cudagraph-capture-sizes 1 2 3 4 "$k" "$((2*k))" "$((3*k))" "$((4*k))" 24 32 40 56 80 112)
elif [[ ${RAKE_GRAPH:-0} == 2 ]]; then
    options+=(--compilation-config '{"prefill_cudagraph_capture_token_sizes":[16,20,24,32,40,48,56,64,80,96,112,128],"decode_cudagraph_capture_request_sizes":[1,2,3,4]}')
fi
if [[ ${RAKE_AHEAD:-0} != 0 ]]; then
    python3 -ISB ./ahead.py "$weights" "$$" "$RAKE_AHEAD" &
fi
exec bash serve.sh "$tag" "$weights" --max-num-seqs 4 --max-num-batched-tokens "${RAKE_BATCH:-8192}" "${options[@]}" \
    --performance-mode interactivity --language-model-only --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking":false}' --speculative-config "$spec"
