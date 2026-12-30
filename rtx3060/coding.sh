#!/bin/bash
# Manual paired task suite against a running local vLLM server.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
tag=$1
name=$2
shift 2
[[ $tag =~ ^[a-zA-Z0-9_-]+$ && $name =~ ^[a-zA-Z0-9_-]+$ ]]
if [[ $# == 0 ]]; then set -- edits new_code fresh writing; fi
for suite in "$@"; do
    [[ "$suite" =~ ^(edits|fresh|new_code|writing|holdout|mixed|transfer)$ ]]
    test ! -f "$name-$suite.jsonl"
done
bash run.sh "$tag" "$name-warm" --warmups 1 --cases 256,128,1,2 >/dev/null
nvidia-smi --query-gpu=timestamp,pstate,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem --format=csv,nounits --loop-ms=500 >"$name-gpu.csv" &
sampler=$!
python3 -ISB hostload.py >"$name-host.csv" &
host_sampler=$!
cleanup() {
    kill -TERM "$sampler" "$host_sampler" 2>/dev/null || true
    wait "$sampler" || true
    wait "$host_sampler" || true
}
trap cleanup EXIT
for suite in "$@"; do
    file="$name-$suite"
    code="$suite"
    fresh=0
    if [[ "$suite" == fresh ]]; then
        code=edits
        fresh=1
    fi
    if [[ "$suite" == transfer ]]; then
        code=edits
        fresh=2
    fi
    { date -u; head -1 /proc/pressure/cpu; head -1 /proc/pressure/io; ps -C rustc,cargo -o comm= |sort |uniq -c || true; } >>"$name-load.txt"
    FRESH_EDITS="$fresh" NEW_CODE_LIMIT=384 python3 -SB "$code.py" --endpoint "$tag.local" --output "$file.jsonl" >"$file-summary.log" 2>&1 || { tail -c 600 "$file-summary.log";exit 1; }
    python3 -ISB - "$file.jsonl" <<'PY'
import json,sys,statistics
from pathlib import Path
p=Path(sys.argv[1])
s=list(map(json.loads,p.read_text().splitlines()))
assert len(s)==6
print(p.name,"time",round(sum(r["e2e_ms"] for r in s)/1000,3),"decode",round(statistics.median(r["decode_tps"] for r in s),2),"tokens",sum(r["gen"] for r in s),flush=True)
PY
done
