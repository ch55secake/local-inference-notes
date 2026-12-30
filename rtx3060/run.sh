#!/bin/bash
# Start a benchmark only after the selected local server is healthy.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
tag=$1
result=$2
shift 2
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $result =~ ^[a-zA-Z0-9_-]+$ ]]
test ! -f "$result.jsonl"
pid=$(cat "$tag.pid")
[[ $pid =~ ^[0-9]+$ ]]
port=$(python3 -ISB -c 'import json,sys;print(json.load(open(sys.argv[1]))["port"])' "$tag.local")
for _ in {1..300}; do
    if ! kill -0 "$pid" 2>/dev/null; then
       echo "Requested server exited."
       exit 2
    fi
    if curl --noproxy '*' --max-time 2 -sf "http://127.0.0.1:$port/health" >/dev/null; then break;fi
    sleep 2
done
curl --noproxy '*' --max-time 5 -sf "http://127.0.0.1:$port/health" >/dev/null
nvidia-smi --query-gpu=timestamp,pstate,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem --format=csv,nounits --loop-ms=500 >"$result-gpu.csv" &
sampler=$!
cleanup() { kill -TERM "$sampler" 2>/dev/null || true; wait "$sampler" || true; }
trap cleanup EXIT
printf '%q ' "$@" >"$result.args"
python3 -ISB measure.py --endpoint "$tag.local" --output "$result.jsonl" "$@" >"$result-summary.log" 2>&1 || { tail -c 900 "$result-summary.log"; exit 1; }
tail -2 "$result-summary.log"
