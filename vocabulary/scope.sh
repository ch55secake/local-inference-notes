#!/bin/bash
# A disposable cgroup on the original Linux test host. Inspect paths before reuse.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=${1:?First argument must be the path to the prepared vLLM environment}
shift
[[ "$base" == /* && -x "$base/.venv/bin/python" && -d "$base/models/q35-4b" ]]
sha256sum -c --status SHA256SUMS
[[ ! -e started && ! -L started ]]
read -r free util temp < <(nvidia-smi --query-gpu=memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits | tr -d ',')
if (( free < 5350 || util > 3 || temp > 62 )); then echo "GPU busy or insufficient memory"; exit 3; fi
if ! awk '/^MemAvailable:/ {ok=$2>=4864*1024} END{exit !ok}' /proc/meminfo ||
    ! awk '/^some/ {split($2,a,"=");ok=(a[2]+0)<6} END {exit !ok}' /proc/pressure/memory; then
    echo "Host memory busy"; exit 3
fi
for d in .venv engine-cache headers models; do
    [[ -d "$base/$d" && ! -e "$d" && ! -L "$d" ]]
    ln -s "$base/$d" "$d"
done
date -u -Is > started
exec sudo -n /usr/bin/systemd-run --scope --quiet --collect \
    -p MemoryHigh=2950M -p MemoryMax=3500M -p MemorySwapMax=0 \
    -p CPUWeight=3 -p CPUQuota=175% -p IOWeight=1 \
    -p 'IOReadBandwidthMax=/dev/sda 20M' -p 'IOWriteBandwidthMax=/dev/sda 2M' \
    -p 'IOReadIOPSMax=/dev/sda 190' \
    -- /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups --reset-env \
       /usr/bin/ionice -c 2 -n 7 /usr/bin/nice -n 13 /bin/bash run.sh "$@"
