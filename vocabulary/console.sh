#!/bin/bash
# Launch from an unprivileged shell beside the prepared 4B runtime.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
app=$PWD
[[ $EUID -ne 0 ]] || { echo "Use an ordinary user account." >&2; exit 2; }
sha256sum -c --status SHA256SUMS || { echo "The files do not match the manifest." >&2; exit 2; }
base=$(realpath "${QWEN_HOME:-..}")
for file in .venv/bin/python models/q35-4b/config.json headers engine-cache; do
    if [[ ! -e "$base/$file" ]]; then
        echo "Set QWEN_HOME to a prepared 4B installation. Missing $file." >&2
        exit 2
    fi
done
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$apps" ]]; then
    echo "GPU already in use. No other process was changed." >&2
    exit 3
fi
if ! nvidia-smi --query-gpu=memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits |
    awk -F ',[[:space:]]*' '
        NF == 3 && $1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+([.][0-9]+)?$/ {
            ok = $1 >= 6000 && $2 <= 3 && $3 <= 65
        }
        END {exit !(NR == 1 && ok)}
    '; then echo "Expected one idle GPU with 6,000 MiB free." >&2; exit 3; fi
if ! awk '/^MemAvailable:/ {ok=$2>=4864*1024} END{exit !ok}' /proc/meminfo; then
    echo "Insufficient available RAM." >&2
    exit 3
fi
root=${TMPDIR:-/tmp}
if [[ -w /dev/shm ]] && awk '$2=="/dev/shm" && $3=="tmpfs" && $4!~/(^|,)noexec(,|$)/{ready=1} END{exit !ready}' /proc/mounts; then
    root=/dev/shm
fi
scratch=$(mktemp -d "$(realpath "$root")/prompt.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"
for part in .venv models headers engine-cache; do ln -s "$base/$part" "$part"; done
ln -s "$app/swift" swift
# The exported client embeds the same environment as the test.
# ENVIRONMENT
export VLLM_LOGGING_LEVEL=WARNING PYTHONDONTWRITEBYTECODE=1
echo "Preparing the local 4B engine. Startup and warmup can take several minutes." >&2
"$venv/bin/python" -B "$app/terminal.py" "$@"
