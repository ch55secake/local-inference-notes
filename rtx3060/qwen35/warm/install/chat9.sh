#!/bin/bash
# Foreground, loopback-only chat. Use ask9.py and stop.sh in a second shell.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Usage: bash chat9.sh NAME [swift|swift4|sprint4|steady|fast|lean|head8|head4]" >&2
    exit 2
fi
unset TEMP_RUNTIME RAKE_HEAD_BITS RAKE_DRAFT_BITS RAKE_GPU_FRACTION RAKE_RESCORE RAKE_VERIFY RAKE_STEADY RAKE_PROFILE RAKE_READAHEAD RAKE_LIBRARY_HINTS
case "${2:-fast}" in
    swift|swift4|sprint4)
        export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
        if ! command -v systemd-run >/dev/null || [[ ! -S "$XDG_RUNTIME_DIR/bus" ]];then
            echo "This profile needs a systemd user session. Log in directly as the serving user." >&2
            exit 1
        fi
        high=6G
        # A 6 GiB soft limit can evict the libraries during the 4B load.
        # Host memory includes reclaimable model pages during startup.
        if [[ $2 != swift ]] && awk '/^MemAvailable:/ {ok=($2>=8*1024*1024)} END{exit !ok}' /proc/meminfo;then
            high=8G
        fi
        if [[ $2 != swift ]]; then
            export RAKE_LIBRARY_HINTS=1
        fi
        if awk '/^MemAvailable:/ { ok = ($2 >= 10*1024*1024) } END {exit !ok}' /proc/meminfo;then
            export RAKE_READAHEAD=1
            high=8G
        fi
        scoring="8-bit output"
        if [[ $2 == sprint4 ]]; then
            scoring="4-bit output and original weights for the leading candidates"
        fi
        echo "Starting $2 with $scoring. Normal requests use block verification. Answers may change." >&2
        echo "The server has swap disabled and a soft host memory limit of ${high%G} GiB." >&2
        exec systemd-run --user --scope --quiet --collect \
            -p "MemoryHigh=$high" -p MemorySwapMax=0 -- bash swift/launch.sh "$1" "$2" ;;
    fast)
        export RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.90
        exec bash fast9.sh 9b p4s96 "$1" ;;
    lean)
        exec bash fast9.sh 9b p3s32 "$1" ;;
    head8|steady)
        echo "Experimental 8-bit main output layer enabled. Answers can change." >&2
        export RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.83 RAKE_HEAD_BITS=8
        if [[ $2 == steady ]]; then
            # The scope ends with this foreground server. Only the two
            # vLLM processes and their children use these memory settings.
            export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
            if ! command -v systemd-run >/dev/null || [[ ! -S "$XDG_RUNTIME_DIR/bus" ]]; then
                echo "Steady needs a systemd user session. Log in directly or run bash chat9.sh $1 head8." >&2
                exit 1
            fi
            export RAKE_STEADY=1
            echo "Steady uses a 6 GiB soft host memory limit and disables swap for this server." >&2
            echo "vLLM releases cached model files after loading. A restart will read them from disk." >&2
            exec systemd-run --user --scope --quiet --collect \
                -p MemoryHigh=6G -p MemorySwapMax=0 -- bash fast9.sh 9b p4s96 "$1"
        fi
        exec bash fast9.sh 9b p4s96 "$1" ;;
    head4)
        echo "Experimental 4-bit main output layer enabled. Answers can change." >&2
        export RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.79 RAKE_HEAD_BITS=4
        exec bash fast9.sh 9b p4s96 "$1" ;;
    *) echo "Select swift, swift4, sprint4, steady, fast, lean, head8 or head4." >&2; exit 2 ;;
esac
