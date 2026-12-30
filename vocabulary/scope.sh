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
# Some drivers return fractional temperatures. Do not use Bash integer math.
if ! nvidia-smi --query-gpu=memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits |
    awk -F ',[[:space:]]*' '
        NF == 3 && $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+([.][0-9]+)?$/ {
            ok = $1 >= 5350 && $2 <= 3 && $3 <= 62
        }
        END {exit !(NR == 1 && ok)}
    '; then echo "GPU busy, unreadable or insufficient memory"; exit 3; fi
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
