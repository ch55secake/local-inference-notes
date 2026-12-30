"""Warm the actual Qwen chat paths and signal when the server can answer.

The server starts this helper once, inside the same systemd user scope. It
exits when the probes complete. It never polls after readiness or on a timer
between real requests. The ephemeral state has no key, prompt or generated text.
"""

import argparse
import http.client
import json
import os
import re
import sys
import time
from pathlib import Path

PROFILES = ("swift", "swift4", "sprint4")
MODES = (
    "normal",
    "quick",
    "greedy",
    "write",
    "draft",
    "raw",
    "normal-one",
    "quick-one",
)


def options(mode, legacy=False):
    if mode not in MODES:
        raise ValueError("Unknown chat preset")
    mode = mode.removesuffix("-one")
    settings = {}
    if mode in ("quick", "draft", "raw"):
        settings["vllm_xargs"] = {"rake_quick": 1}
    if mode == "quick" and not legacy:
        settings.update(top_k=20, repetition_penalty=1.08)
    if mode in ("write", "draft"):
        settings.update(top_k=20, top_p=0.8, presence_penalty=1.5)
    return settings


def matching(root, name, pid, port):
    try:
        proc = Path("/proc", str(pid))
        if pid < 2 or proc.stat().st_uid != os.getuid():
            return False
        saved = root / (name + ".pid")
        if (
            saved.is_symlink()
            or saved.stat().st_uid != os.getuid()
            or int(saved.read_text()) != pid
        ):
            return False
        cmd = (proc / "cmdline").read_bytes().replace(b"\x00", b" ")
        return (
            (proc / "cwd").resolve() == root
            and b"vllm" in cmd.lower()
            and f"--port {port} ".encode() in cmd
        )
    except (ValueError, OSError):
        return False


def state_path(cfg):
    runtime = Path(cfg["runtime"])
    if not (
        runtime.is_absolute()
        and re.fullmatch(rf"qchat-{os.getuid()}[.][a-zA-Z0-9]{{8}}", runtime.name)
    ):
        raise ValueError("Invalid chat runtime")
    if (
        runtime.is_symlink()
        or runtime.stat().st_uid != os.getuid()
        or runtime.stat().st_mode & 0o077
    ):
        raise PermissionError("Insecure chat runtime")
    return runtime / "ready.json"


def health(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", "/health")
        return conn.getresponse().status == 200
    except (http.client.HTTPException, OSError):
        return False
    finally:
        conn.close()


def phase(cfg, pid):
    if "runtime" not in cfg:
        return {"phase": "legacy"}
    path = state_path(cfg)
    try:
        data = json.loads(path.read_text())
        if data["pid"] != pid:
            raise RuntimeError("The server session changed.")
        return data
    except FileNotFoundError:
        return {"phase": "loading"}


def warm(cfg, mode):
    body = {
        "model": "bench",
        "messages": [
            {
                "role": "user",
                "content": "Write a brief description of a sunny afternoon.",
            }
        ],
        "temperature": 0.0
        if mode == "greedy"
        else (1.0 if mode.endswith("-one") else 0.7),
        "top_p": 1.0,
        "seed": 972,
        "max_tokens": 12,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        **options(mode),
    }
    headers = {
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
    }
    conn = http.client.HTTPConnection("127.0.0.1", cfg["port"], timeout=180)
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} in {mode} probe")
        first = None
        done = False
        reason = None
        tokens = 0
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            x = json.loads(data)
            if x.get("error"):
                raise RuntimeError("Server error during warmup")
            for c in x.get("choices", ()):
                if (
                    first is None
                    and ((c.get("delta") or {}).get("content") or "").strip()
                ):
                    first = time.monotonic()
                if c.get("finish_reason"):
                    reason = c["finish_reason"]
            tokens = (x.get("usage") or {}).get("completion_tokens") or tokens
        if first is None or not done or reason not in ("stop", "length") or tokens < 2:
            raise RuntimeError(f"Incomplete {mode} warmup response")
        return {
            "mode": mode,
            "first_ms": round((first - start) * 1000, 3),
            "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
            "tokens": tokens,
        }
    finally:
        conn.close()


def prepare(root, name, pid):
    path = root / (name + ".local")
    if (
        path.is_symlink()
        or path.stat().st_uid != os.getuid()
        or path.stat().st_mode & 0o077
    ):
        raise PermissionError("Expected a private endpoint file")
    cfg = json.loads(path.read_text())
    dest = state_path(cfg)
    status = {"phase": "loading", "pid": pid, "probes": []}

    def publish():
        tmp = dest.with_name("writing.json")
        with tmp.open("w") as out:
            json.dump(status, out)
        tmp.replace(dest)

    try:
        publish()
        started = time.monotonic()
        # The launcher has just written its PID before exec of the server.
        while not matching(root, name, pid, cfg["port"]):
            if os.getppid() != pid:
                return
            if time.monotonic() - started > 90:
                raise RuntimeError("The expected server process did not start.")
            time.sleep(0.15)
        while matching(root, name, pid, cfg["port"]) and os.getppid() == pid:
            if health(cfg["port"]):
                break
            time.sleep(0.35)
        else:
            return
        begin = time.monotonic()
        status.update(phase="warming", health_s=round(begin - started, 3))
        modes = cfg["paths"]
        if tuple(modes) != MODES:
            raise ValueError("Inconsistent warmup configuration")
        for mode in modes:
            if not matching(root, name, pid, cfg["port"]) or os.getppid() != pid:
                return
            status["mode"] = mode
            publish()
            result = warm(cfg, mode)
            status["probes"].append(result)
            print(f"Prepared {mode} in {result['elapsed_ms']:.0f} ms.", flush=True)
        status.update(phase="ready", warm_s=round(time.monotonic() - begin, 3))
        publish()
        print(
            f"{name} is ready for chat. Initial preparation took {status['warm_s']:.2f} s after the API started.",
            flush=True,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        RuntimeError,
        http.client.HTTPException,
    ) as exc:
        if not dest.parent.is_dir() or os.getppid() != pid:
            return
        status.update(phase="failed", error=type(exc).__name__)
        publish()
        print(
            f"Warmup failed during {status.get('mode', 'startup')} ({type(exc).__name__}). See the server log.",
            file=sys.stderr,
            flush=True,
        )


def wait(root, name, cfg, pid, timeout, verbose=True):
    start = time.monotonic()
    message = ""
    previous = 0.0
    while True:
        if not matching(root, name, pid, cfg["port"]):
            raise RuntimeError(f"{name} has no matching server process.")
        state = phase(cfg, pid)
        stage = state["phase"]
        if stage == "ready":
            return state
        if stage == "legacy" and health(cfg["port"]):
            return state
        if stage == "failed":
            raise RuntimeError(
                f"{name} warmup failed during {state.get('mode', 'startup')}. See the server log."
            )
        elapsed = time.monotonic() - start
        summary = f"preparing {state['mode']}" if stage == "warming" else "loading"
        if elapsed >= timeout:
            raise TimeoutError(f"{name} is {summary}.")
        if verbose and (summary != message or elapsed - previous >= 20):
            print(
                f"{name} is {summary}. Waited {elapsed:.1f} s.",
                file=sys.stderr,
                flush=True,
            )
            previous = elapsed
            message = summary
        time.sleep(0.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("pid", type=int)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or os.getppid() != args.pid:
        parser.error("Start via chat9.sh.")
    prepare(Path(__file__).resolve().parent, args.name, args.pid)
