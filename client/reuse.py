"""Distinguish model delay from process startup by keeping both clients open."""

import argparse
import hashlib
import json
import os
import re
import select
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import measure

CLIENTS = ("python", "go", "python-open", "go-open")
STEPS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
HERE = Path(__file__).resolve().parent


def plan(items):
    if (
        len(items) != 28
        or len(set(items)) != 28
        or any("\n" in q or q.strip() != q for q in items)
    ):
        raise ValueError("Expected 28 distinct single-line requests")
    for i, prompt in enumerate(items):
        for j, which in enumerate(STEPS[i % 4]):
            yield i, j, prompt, CLIENTS[which]


def command(client, name):
    prefix = (
        ["python3", "-SB", "ask9.py"]
        if client.startswith("python")
        else [str(HERE / "ask")]
    )
    args = [name, "--drafts", "4", "--seed", "359", "--max-tokens", "1536", "--no-wait"]
    return prefix + args + (["--interactive"] if client.endswith("-open") else [])


def session(cmd):
    start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    try:
        if not select.select([proc.stderr], [], [], 30)[0]:
            raise TimeoutError("No interactive client")
        line = proc.stderr.readline()
        if not line.startswith(
            (b"Ready for prompts.", b"Enter one independent message")
        ):
            raise RuntimeError("Unknown interactive client")
        if proc.poll() is not None:
            raise RuntimeError("Interactive startup failed")
        return proc, round(1000 * (time.perf_counter() - start), 5)
    except BaseException:
        proc.kill()
        proc.wait()
        raise


def close(proc):
    if proc.poll() is None:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    proc.stdout.close()
    proc.stderr.close()


def opened(proc, text):
    start = time.perf_counter()
    if proc.stdin.write(text) != len(text):
        raise RuntimeError("Partial prompt")
    output = bytearray()
    diag = bytearray()
    first = visible = None
    while True:
        timeout = max(0, 180 - (time.perf_counter() - start))
        fds = select.select([proc.stdout, proc.stderr], [], [], timeout)[0]
        if not fds:
            raise TimeoutError("No stream progress")
        for fd in fds:
            chunk = os.read(fd.fileno(), 16384)
            now = time.perf_counter()
            if not chunk:
                raise RuntimeError("Client exited mid-reply")
            if fd == proc.stdout:
                if first is None:
                    first = now
                output.extend(chunk)
                if visible is None and output.decode(errors="ignore").strip():
                    visible = now
            else:
                diag.extend(chunk)
        if len(output) > 2**20 or len(diag) > 65536:
            raise RuntimeError("Unexpected response length")
        # stdout is written before the final complete timing line. Drain it
        # even if both pipes became readable during one scheduler timeslice.
        if (
            diag.endswith(b"\n")
            and b", finish " in diag
            and not select.select([proc.stdout], [], [], 0)[0]
        ):
            break
    report = diag.decode()
    ((tokens, seconds, finish),) = measure.LAST.findall(report)
    (delay,) = measure.FIRST.findall(report)
    if first is None or visible is None or not output.endswith(b"\n"):
        raise RuntimeError("Invalid response")
    return {
        "first_ms": round(1000 * (first - start), 5),
        "visible_ms": round(1000 * (visible - start), 5),
        "wall_ms": round(1000 * (now - start), 5),
        "reported_visible_ms": int(delay),
        "reported_total_ms": round(1000 * float(seconds)),
        "reply": output[:-1].decode(),
        "finish": finish,
        "tokens": int(tokens),
    }


def cooling():
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            state = measure.host()
        except RuntimeError:
            print("Host busy", flush=True)
            time.sleep(10)
            continue
        g = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        heat, mem = map(float, g.strip().split(","))
        if mem > 7100:
            raise RuntimeError("Other GPU process present")
        if heat < 75:
            return dict(state, gpu_c=heat, gpu_mib=mem)
        print("Cooling", heat, flush=True)
        time.sleep(7)
    raise RuntimeError("No quiet interval for the next prompt")


def observed(server, name, opened_clients, prompt, key):
    from sample import counters
    from track import active, snapshot

    cfg, pid, engine, group = server
    if active(cfg):
        raise RuntimeError("Server busy")
    before = counters(cfg)
    proc = snapshot(pid, engine, group)
    epoch = time.time()
    line = prompt + "\n"
    if key in opened_clients:
        data = opened(opened_clients[key], line.encode())
    else:
        data = measure.launch(command(key, name), line)
    changes = measure.delta(snapshot(pid, engine, group), proc)
    delta = measure.delta(counters(cfg), before)
    if (
        delta["request_prefill_time_seconds_count"] != 1
        or active(cfg)
        or delta["draft_tokens"] != 4 * delta["drafts"]
    ):
        raise RuntimeError("Request could not be isolated")
    return dict(
        client=key,
        epoch=epoch,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        counts=delta,
        proc=changes,
        **data,
    )


def run(directory, name):
    from track import read_config

    if not re.fullmatch("[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid server name")
    os.umask(0o077)
    os.chdir(directory)
    for filename in ("ask9.py", "ready9.py"):
        if (
            hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            != (HERE / (filename + ".sha256")).read_text().strip()
        ):
            raise RuntimeError("Client changed")
    server = read_config(name)
    if server[0].get("profile") != "sprint4" or server[0].get("draft_lengths") != [
        2,
        4,
        6,
        8,
    ]:
        raise ValueError("Expected the measured 4B service")
    items = json.loads((HERE / "messages.json").read_text())
    jobs = list(plan(items))
    with ExitStack() as stack:
        opened_clients = {}
        launch = {}
        for key in CLIENTS[2:]:
            proc, elapsed = session(command(key, name))
            stack.callback(close, proc)
            opened_clients[key] = proc
            launch[key] = elapsed
        with (HERE / "startup.json").open("x") as f:
            json.dump(launch, f)
            print(file=f)
        for stem, queue in [
            (
                "prime",
                [
                    (-1, j, measure.PRIME["prompt"], key)
                    for j, key in enumerate(("go", "python", "go-open", "python-open"))
                ],
            ),
            ("result", jobs),
        ]:
            with (HERE / (stem + ".jsonl")).open("x") as f:
                for i, j, prompt, key in queue:
                    if j == 0:
                        state = cooling()
                        print("Set", i, state, flush=True)
                    row = observed(server, name, opened_clients, prompt, key)
                    print(
                        json.dumps(
                            dict(case=i, ordinal=j, host=state, **row),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        file=f,
                        flush=True,
                    )
                print("Completed", stem, len(queue), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("name")
    args = p.parse_args()
    run(args.directory, args.name)
