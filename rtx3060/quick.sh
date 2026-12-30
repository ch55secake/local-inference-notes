#!/bin/bash
# Warm single-stream profiles for the staged 4B model on Rake.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
profile="${1:-}"
name="${2:-}"
if [[ ! "$name" =~ ^[a-zA-Z0-9_-]+$ || $# != 2 ]]; then
    echo "Usage: bash quick.sh {generate|edit|native|control|original|head8} RUN_NAME" >&2
    exit 2
fi
if test -f "$name.pid"; then
    old_pid=$(cat "$name.pid")
    if [[ ! "$old_pid" =~ ^[0-9]+$ ]] || kill -0 "$old_pid" 2>/dev/null; then
        echo "This run name is already in use." >&2
        exit 1
    fi
fi
target=q4
if [[ "$profile" == head8 ]]; then
    target=q4h8
    echo "Experimental output projection. This setting changes the verifier." >&2
fi
test -s "models/$target/model.safetensors" && test -s "models/$target/config.json" || { echo "Stage $target first." >&2; exit 1; }
# All profiles use loopback binding and identical scheduler limits.
launcher=serve.sh
flags=(--max-num-seqs 4 --max-num-batched-tokens 8192 --performance-mode interactivity)
case "$profile" in
    generate|original|head8)
        if [[ "$profile" == head8 ]]; then
            variant=e4
            k=3
        elif [[ "$profile" == generate ]]; then
            variant=e4
            k=3
        else
            variant=eagle
            k=3
        fi
        test -s "models/$variant/model.safetensors" || { echo "Stage $variant first." >&2; exit 1; }
        config=$(python3 -ISB - "$PWD/models/$variant" "$k" <<'PY'
import sys,json
print(json.dumps(dict(method="eagle3",model=sys.argv[1],num_speculative_tokens=int(sys.argv[2]))))
PY
)
        flags+=(--speculative-config "$config")
        ;;
    edit)
        launcher=align_env.sh
        flags+=(--speculative-config '{"method":"aligned_gap","num_speculative_tokens":31,"prompt_lookup_min":1,"prompt_lookup_max":12}')
        ;;
    native)
        flags+=(--speculative-config '{"method":"ngram","num_speculative_tokens":31,"prompt_lookup_min":1,"prompt_lookup_max":8}')
        ;;
    control) ;;
    *) echo "Unknown profile." >&2; exit 2 ;;
esac
export RAKE_GPU_FRACTION="${RAKE_GPU_FRACTION:-0.60}"
exec bash "$launcher" "$name" "$PWD/models/$target" "${flags[@]}"
