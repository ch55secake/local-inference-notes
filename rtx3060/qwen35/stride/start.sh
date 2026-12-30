#!/bin/bash
# Only for our disposable, privately staged Rake experiment, no permanent unit.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=${1:?Specify the existing vLLM directory}
[[ "$base" == /* && -x "$base/.venv/bin/vllm" && -d "$base/models/q35-4b" && ! -e look.pid ]]
for item in .venv engine-cache headers models; do
    if [[ ! -e "$item" && ! -L "$item" ]]; then ln -s "$base/$item" "$item"; fi
    [[ "$(realpath "$item")" == "$(realpath "$base/$item")" ]]
done
mkdir -p config work
high=5500M
limit=6500M
if ! awk '/^MemAvailable:/ {ok=$2>=8*1024*1024} END{exit !ok}' /proc/meminfo; then
    high=5000M
    limit=5750M
fi
if [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -gt 300 ]] || ! awk '/^MemAvailable:/ {ok=$2>=7*1024*1024} END{exit !ok}' /proc/meminfo; then
    echo 'Host memory or GPU is busy. No new server started.'
    exit 3
fi
# The scope has its own constraints. Drop privilege before entering any user scripts.
exec sudo -n /usr/bin/systemd-run --scope --quiet --collect \
    -p "MemoryHigh=$high" -p "MemoryMax=$limit" -p MemorySwapMax=0 \
    -p CPUWeight=5 -p CPUQuota=275% -p IOWeight=1 \
    -p 'IOReadBandwidthMax=/dev/sda 24M' -p 'IOWriteBandwidthMax=/dev/sda 2M' \
    -p 'IOReadIOPSMax=/dev/sda 225' \
    -- /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups --reset-env \
       /usr/bin/ionice -c 3 /usr/bin/nice -n 12 /bin/bash swift/launch.sh look sprint4
