#!/bin/bash
# One bounded paired run and its GPU samples. Keep endpoints out of the results.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
name=${1:?Choose a fresh result name}
shift
[[ "$name" =~ ^[a-z0-9_-]+$ ]]
set -o noclobber
[[ ! -e "$name.jsonl" && ! -e "$name.trace" && ! -e "$name.gpu" && ! -e "$name.out" ]]
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.current.graphics,clocks_event_reasons.sw_thermal_slowdown \
    --format=csv,noheader,nounits --loop-ms=500 >"$name.gpu" &
watcher=$!
cleanup(){
    if kill -0 "$watcher" 2>/dev/null; then kill -TERM "$watcher"; fi
    wait "$watcher" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
case "$name" in
    position) nice -n 10 python3 -SB placement.py --live >"$name.out"; tail -3 "$name.out"; exit 0 ;;
    prefill) nice -n 10 python3 -SB lengths.py --live >"$name.out"; tail -4 "$name.out"; exit 0 ;;
    concurrentback) nice -n 10 python3 -SB concurrent_chat.py --live --reverse >"$name.out"; tail -3 "$name.out"; exit 0 ;;
    concurrent) nice -n 10 python3 -SB concurrent_chat.py --live >"$name.out"; tail -3 "$name.out"; exit 0 ;;
esac
nice -n 10 python3 -SB bench.py look "$name.jsonl" "$@" >"$name.out"
printf '%s\n' "$name"
grep -E '^(width|Identical)' "$name.out"
