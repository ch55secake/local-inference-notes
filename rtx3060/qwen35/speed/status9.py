"""Check a local Qwen server without printing its credentials."""

import argparse
import http.client
import json
import os
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="demo")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Use a plain server name.")
    root = Path(__file__).resolve().parent
    pidfile = root / (args.name + ".pid")
    endpoint = root / (args.name + ".local")
    if not pidfile.is_file() or not endpoint.is_file():
        print(f"{args.name} is stopped.")
        return 1
    if any(
        p.stat().st_uid != os.getuid() or p.is_symlink() for p in (pidfile, endpoint)
    ):
        parser.error("These session files do not belong to this account.")
    try:
        pid = int(pidfile.read_text())
        port = int(json.loads(endpoint.read_text())["port"])
        process = Path("/proc") / str(pid)
        if pid < 2 or not process.is_dir() or process.stat().st_uid != os.getuid():
            raise ProcessLookupError
        cmd = (process / "cmdline").read_bytes().replace(b"\0", b" ")
        if (
            (process / "cwd").resolve() != root
            or b"vllm" not in cmd.lower()
            or f"--port {port} ".encode() not in cmd
        ):
            raise ProcessLookupError
    except (FileNotFoundError, ProcessLookupError, ValueError, KeyError):
        print(f"{args.name} has no matching server process.")
        return 1
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        connection.request("GET", "/health")
        ready = connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        ready = False
    finally:
        connection.close()
    if ready:
        print(f"{args.name} is ready.")
        return 0
    print(f"{args.name} is running. The health check has not passed yet.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
