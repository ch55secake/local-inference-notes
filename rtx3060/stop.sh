#!/bin/bash
# Only terminate the vLLM server which our private endpoint file describes.
set -euo pipefail
cd "$(dirname "$0")"
[[ $1 =~ ^[a-zA-Z0-9_-]+$ ]]
python3 -ISB - "$1" <<'PY'
from pathlib import Path
import json, os, signal, sys
tag = sys.argv[1]
pid = int(Path(tag + ".pid").read_text())
port = str(json.loads(Path(tag + ".local").read_text())["port"])
p = Path("/proc") / str(pid)
if not p.exists():
    print("Already stopped")
    sys.exit()
assert p.stat().st_uid == os.getuid() and p.joinpath('cwd').resolve() == Path.cwd()
args = p.joinpath("cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")
assert "vllm" in args.lower() and ("--port " + port in args or "apiserver" in args.lower()), args[:100]
os.kill(pid,signal.SIGTERM)
print("Requested clean shutdown", pid)
PY
