#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
d="$PWD"
tag=$1; shift
weights=$1; shift
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]]
test -f "$weights/config.json"
test -x "$d/.venv/bin/vllm"
export PATH="$d/.venv/bin:/usr/local/bin:/usr/bin:/bin"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0 VLLM_LOGGING_LEVEL=INFO VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1
cache=$(realpath -m "$d/engine-cache")
export XDG_CACHE_HOME="$cache" HF_HOME="$cache/hf"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
if [[ ${P_COLD:-0} == 1 ]];then
    export TRITON_CACHE_DIR="$d/work/$tag-compiler"
    test -d "$TRITON_CACHE_DIR"
fi
export TORCHINDUCTOR_COMPILE_THREADS=2 MAX_JOBS=2 CUDA_CACHE_PATH="$cache/cuda"
export PYTHONDONTWRITEBYTECODE=1
if [[ -f "$d/headers/usr/include/python3.12/Python.h" ]]; then
    export CPATH="$d/headers/usr/include/python3.12:$d/headers/usr/include${CPATH:+:$CPATH}"
fi
if [[ ${VLLM_LOCAL_CUDA:-1} == 1 ]]; then
    cu="$d/.venv/lib/python3.12/site-packages/nvidia/cu13"
    if [[ -x "$cu/bin/nvcc" ]]; then
        cu=$(realpath "$cu")
        export CUDA_HOME="$cu" CUDA_PATH="$cu" PATH="$cu/bin:$PATH"
        if [[ -e "$cu/lib/libcudart.so.13" ]]; then
            mkdir -p "$cache/cuda-link"
            [[ -e "$cache/cuda-link/libcudart.so" ]] || ln -s "$cu/lib/libcudart.so.13" "$cache/cuda-link/libcudart.so"
            export LIBRARY_PATH="$cache/cuda-link:$cu/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
            export LD_LIBRARY_PATH="$cu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        export FLASHINFER_WORKSPACE_BASE="$cache/flashinfer"
    fi
fi
if [[ ! ${RAKE_PROFILE:-} =~ ^(swift|swift4|sprint4)$ ]];then
    unset TEMP_RUNTIME
fi
export TMPDIR="${TEMP_RUNTIME:-$d/work}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
if [[ ${RAKE_STEADY:-0} == 1 ]]; then
    # Reuse bytecode across launches without writing to the virtual environment.
    export PYTHONPYCACHEPREFIX="$XDG_CACHE_HOME/pyc-9"
    mkdir -p "$PYTHONPYCACHEPREFIX"
    unset PYTHONDONTWRITEBYTECODE
    set -- "$@" --release-weight-page-cache
fi
port=$(python -ISB - "$tag" <<'PY'
import secrets,socket,sys,json,os
from pathlib import Path
with socket.socket()as s:
    s.bind(('127.0.0.1',0))
    port=s.getsockname()[1]
file=Path(sys.argv[1]+'.local')
data=dict(port=port,key=secrets.token_urlsafe(32))
if os.environ.get("RAKE_PROFILE") in ("swift", "swift4", "sprint4"):
    data["profile"]=os.environ["RAKE_PROFILE"]
    if os.environ.get("TEMP_RUNTIME"):
        data["runtime"]=os.environ["TEMP_RUNTIME"]
        sys.path.insert(0, os.getcwd())
        import ready9
        data["paths"]=ready9.MODES
with file.open("x") as out:
    json.dump(data,out)
print(port)
PY
)
export VLLM_API_KEY=$(python -ISB -c 'import json,sys;print(json.load(open(sys.argv[1]))["key"])' "$tag.local")
echo "$$" > "$tag.pid"
if [[ -n ${TEMP_RUNTIME:-} ]]; then
    python3 -ISB ready9.py "$tag" "$$" &
fi
defaults=()
[[ " $* " == *" --max-num-seqs "* ]] || defaults+=(--max-num-seqs 32)
[[ " $* " == *" --max-num-batched-tokens "* ]] || defaults+=(--max-num-batched-tokens 4096)
[[ " $* " == *" --enable-prefix-caching "* ]] || defaults+=(--disable-prefix-caching)
exec .venv/bin/vllm serve "$weights" --served-model-name bench --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 1 --gpu-memory-utilization "${RAKE_GPU_FRACTION:-0.78}" --max-model-len 4096 \
    --seed 17 "${defaults[@]}" "$@"
