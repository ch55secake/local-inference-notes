#!/bin/bash
# Offline vLLM. Launch once in a private staging directory, using scope.sh.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ $EUID -ne 0 && ! -e result.jsonl && ! -e engine.log && ! -e samples.gpu ]]
# Prefer reclaiming this disposable benchmark over other work on a shared host.
if (( $(cat /proc/$$/oom_score_adj) < 750 )); then
    echo 750 > /proc/$$/oom_score_adj
fi
# Resolve the environment directory, keeping bin/python inside the venv.
# An ephemeral prefix would create a separate tree of Python bytecode.
venv=$(realpath .venv)
export PATH="$venv/bin:/usr/local/bin:/usr/bin:/bin"
export RAKE_PROFILE=sprint4 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0 VLLM_LOGGING_LEVEL=INFO PYTHONUNBUFFERED=1
export VLLM_CONFIG_ROOT="$PWD/config" XDG_CONFIG_HOME="$PWD/config" TMPDIR="$PWD/work"
export TORCH_EXTENSIONS_DIR="$PWD/work/torch_ext" NUMBA_CACHE_DIR="$PWD/work/numba"
export PYTHONPATH="$PWD/swift"
cache=$(realpath "$PWD/engine-cache")
export XDG_CACHE_HOME="$cache" HF_HOME="$cache/hf" VLLM_CACHE_ROOT="$cache/vllm"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=1 CUDA_CACHE_PATH="$cache/cuda"
export PYTHONPYCACHEPREFIX="$cache/pyc-9"
export CPATH="$PWD/headers/usr/include/python3.12:$PWD/headers/usr/include"
cu=$(realpath "$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13")
if [[ -x "$cu/bin/nvcc" ]]; then
    export CUDA_HOME="$cu" CUDA_PATH="$cu" PATH="$cu/bin:$PATH"
    export LIBRARY_PATH="$cache/cuda-link:$cu/lib" LD_LIBRARY_PATH="$cache/cuda-link:$cu/lib"
    export FLASHINFER_WORKSPACE_BASE="$cache/flashinfer"
fi
mkdir -p config work
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.current.graphics,clocks_event_reasons.sw_thermal_slowdown \
  --format=csv,noheader,nounits --loop-ms=500 >samples.gpu &
watcher=$!
cleanup(){
    if kill -0 "$watcher" 2>/dev/null; then kill -TERM "$watcher"; fi
    wait "$watcher" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
"$venv/bin/python" engine.py "$@" >engine.log 2>&1
