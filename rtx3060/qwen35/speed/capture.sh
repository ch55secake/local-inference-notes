#!/bin/bash
# Run a foreground server and capture startup, serving and shutdown samples.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# != 4 || ! $1 =~ ^(fast9|quick)\.sh$ || $2 != 9b || ! $4 =~ ^qz[a-z0-9]+$ ]]; then
    echo "Usage: bash capture.sh fast9.sh 9b p3s32 qzexample" >&2
    exit 2
fi
tag=$4
for suffix in pid local cli started log jsonl; do
    test ! -e "$tag.$suffix"
done
test ! -e "$tag-lifetime.csv"
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -E '^[0-9]+'; then
    echo 'Another compute job is using the card.' >&2
    exit 1
fi
{
    for name in RAKE_DRAFT_BITS RAKE_GPU_FRACTION RAKE_RESCORE RAKE_VERIFY RAKE_HEAD_BITS; do
        if [[ -v $name ]]; then printf '%s=%q ' "$name" "${!name}"; fi
    done
    printf 'bash %q %q %q %q\n' "$@"
} >"$tag.cli"
date +%s.%N >"$tag.started"
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,clocks_event_reasons.sw_thermal_slowdown \
    --format=csv,nounits --loop-ms=100 >"$tag-lifetime.csv" &
sampler=$!
trap 'kill -TERM "$sampler" 2>/dev/null || true; wait "$sampler" || true' EXIT
nice -n 4 bash "$@" >"$tag.log" 2>&1
