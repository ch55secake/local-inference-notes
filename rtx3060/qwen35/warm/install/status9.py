"""Check a local Qwen server without printing its credentials."""

import argparse
import json
import os
import re
from pathlib import Path

import ready9


def show_io(scope):
    """Linux counts wall time when at least one task was waiting for I/O."""
    try:
        record = next(
            row
            for row in (scope / "io.pressure").read_text().splitlines()
            if row.startswith("some ")
        )
        parts = dict(token.split("=", 1) for token in record.split()[1:])
        seconds = int(parts["total"]) / 1e6
        recent = float(parts["avg10"])
    except (KeyError, ValueError, OSError, StopIteration):
        return
    print(
        f"Server scope I/O stalls since launch {seconds:.2f} s, 10-second average {recent:.1f}%."
    )


def show_memory(process):
    """Read only this server's private systemd scope on cgroup v2."""
    try:
        rows = (process / "cgroup").read_text().splitlines()
        group = next(x[3:] for x in rows if x.startswith("0::/"))
        scope = Path("/sys/fs/cgroup") / group.lstrip("/")
        if not scope.name.startswith("run-") or scope.suffix != ".scope":
            print("This server has no dedicated user scope.")
            return
        high = (scope / "memory.high").read_text().strip()
        limit = (scope / "memory.swap.max").read_text().strip()
        swapped = int((scope / "memory.swap.current").read_text())
        current = int((scope / "memory.current").read_text())
        soft = "unlimited" if high == "max" else f"{int(high) / 2**30:g} GiB"
        policy = "disabled" if limit == "0" else "enabled"
        print(
            f"Host RAM {current / 2**30:.2f} GiB including file cache, "
            f"soft limit {soft}, swap {policy} ({swapped / 2**20:.1f} MiB used)."
        )
    except (OSError, ValueError, StopIteration):
        print("The server's memory counters are unavailable.")
        return
    show_io(scope)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="demo")
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Show host memory, swap and I/O stalls for steady, swift, swift4 or sprint4.",
    )
    parser.add_argument(
        "--wait", action="store_true", help="Wait for startup and warmup to finish."
    )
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
        cfg = json.loads(endpoint.read_text())
        port = int(cfg["port"])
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
    if args.memory:
        if cfg.get("profile") in ready9.PROFILES:
            size = "4B" if cfg["profile"] != "swift" else "9B"
            print(
                f"Qwen3.5-{size} on {cfg['profile']}. Request --quick for relaxed verification."
            )
        if not args.wait:
            show_memory(process)
    try:
        result = ready9.wait(root, args.name, cfg, pid, 900 if args.wait else 0)
    except TimeoutError as exc:
        print(exc)
        return 2
    except (RuntimeError, OSError, ValueError) as exc:
        print(str(exc))
        return 1
    if args.memory and args.wait:
        show_memory(process)
    if result["phase"] == "ready":
        if not ready9.health(port):
            print(f"{args.name} is running but the health check failed.")
            return 2
        print(
            f"API startup {result['health_s']:.2f} s, generation warmup {result['warm_s']:.2f} s."
        )
    print(f"{args.name} is ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
