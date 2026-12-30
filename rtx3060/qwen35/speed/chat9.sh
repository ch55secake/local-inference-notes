#!/bin/bash
# Foreground, loopback-only chat. Use ask9.py and stop.sh in a second shell.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Usage: bash chat9.sh NAME [fast|lean|head8|head4]" >&2
    exit 2
fi
unset RAKE_HEAD_BITS RAKE_DRAFT_BITS RAKE_GPU_FRACTION RAKE_RESCORE RAKE_VERIFY
case "${2:-fast}" in
    fast)
        export RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.90
        exec bash fast9.sh 9b p4s96 "$1" ;;
    lean)
        exec bash fast9.sh 9b p3s32 "$1" ;;
    head8)
        echo "Experimental 8-bit main output layer enabled. Answers can change." >&2
        export RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.83 RAKE_HEAD_BITS=8
        exec bash fast9.sh 9b p4s96 "$1" ;;
    head4)
        echo "Experimental 4-bit main output layer enabled. Answers can change." >&2
        export RAKE_DRAFT_BITS=4 RAKE_GPU_FRACTION=0.79 RAKE_HEAD_BITS=4
        exec bash fast9.sh 9b p4s96 "$1" ;;
    *) echo "Select fast, lean, head8 or head4." >&2; exit 2 ;;
esac
