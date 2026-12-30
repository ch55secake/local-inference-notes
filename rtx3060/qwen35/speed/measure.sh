#!/bin/bash
# Single-client timings, with only local CPU/GPU telemetry.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
tag=$1; run=$2; shift 2
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $run =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -f "$run.jsonl"
pid=$(cat "$tag.pid")
[[ $pid =~ ^[0-9]+$ ]]
port=$(python3 -ISB -c 'import json,sys;print(json.load(open(sys.argv[1]))["port"])' "$tag.local")
for _ in {1..900}; do
    kill -0 "$pid" || exit 2
    if curl --noproxy '*' --max-time 2 -sf "http://127.0.0.1:$port/health" >/dev/null; then break;fi
    sleep 2
done
curl --noproxy '*' --max-time 3 -sf "http://127.0.0.1:$port/health" >/dev/null
nvidia-smi --query-gpu=timestamp,pstate,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem --format=csv,nounits --loop-ms=500 >"$run-gpu.csv" &
gpu=$!
python3 -ISB hostload.py >"$run-host.csv" &
cpu=$!
cleanup() {
    kill -TERM "$gpu" "$cpu" 2>/dev/null || true
    wait "$gpu" || true
    wait "$cpu" || true
}
trap cleanup EXIT
printf '%q ' bash measure.sh "$tag" "$run" "$@" >"$run.args"
python3 -SB prefill.py "$tag" "$run.jsonl" "$@"
