#!/bin/bash
# Only terminate the vLLM server which our private endpoint file describes.
set -euo pipefail
cd "$(dirname "$0")"
[[ $1 =~ ^[a-zA-Z0-9_-]+$ ]]
python3 -ISB - "$1" <<'PY'
from pathlib import Path
import json, os, select, signal, sys
tag = sys.argv[1]
files = [Path(tag + ".pid"), Path(tag + ".local")]
if not any(x.exists() for x in files):
    print("Already stopped")
    sys.exit()
assert all(f.is_file() and not f.is_symlink() and f.stat().st_uid == os.getuid() for f in files)
original = [f.read_bytes() for f in files]
pid = int(original[0])
assert pid > 1
port = str(json.loads(original[1])["port"])
p = Path("/proc") / str(pid)
try:
    fd = os.pidfd_open(pid)
    assert p.stat().st_uid == os.getuid() and p.joinpath('cwd').resolve() == Path.cwd()
    args = p.joinpath("cmdline").read_bytes().replace(b"\0",b" ").decode(errors="replace")
    assert "vllm" in args.lower() and ("--port " + port + " " in args or "apiserver" in args.lower())
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    if not poller.poll(60000):
        sys.exit("Still shutting down. Endpoint files preserved.")
    os.close(fd)
except ProcessLookupError:
    pass
assert [f.read_bytes() for f in files] == original
for f in files:
    f.unlink()
print("Stopped", pid, "and removed the private endpoint files.")
PY
