#!/bin/bash
# Only load the experimental proposer for the lifetime of this server.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p work
plug=$(mktemp -d "$PWD/work/proposer.XXXXXXXX")
meta="$plug/rake_aligned-0.1.dist-info"
mkdir "$meta"
printf '%s\n' 'Metadata-Version: 2.1' 'Name: rake-aligned' 'Version: 0.1' >"$meta/METADATA"
printf '%s\n' '[vllm.general_plugins]' 'rake_aligned = rake_register:register' >"$meta/entry_points.txt"
cp rake_register.py rake_align.py "$plug/"
export PYTHONPATH="$plug"
exec bash serve.sh "$@"
