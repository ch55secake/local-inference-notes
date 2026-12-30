"""Wall clock for fresh stdin-to-stdout commands on the same idle local service."""

import argparse
import hashlib
import json
import os
import re
import resource
import select
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOCK = time.perf_counter
CLIENTS = ["python", "go"]
FIRST = re.compile(r"([0-9]+) ms to first text, ")
LAST = re.compile(r"([0-9]+) tokens in ([0-9.]+) s .*?, finish (length|stop)")
PRIME = {
    "case": "prime",
    "prompt": "Return only the word blue.",
    "seed": 352,
    "temperature": 0.7,
    "limit": 24,
}


def plan(items):
    if len(items) != 30 or len({a["prompt"] for a in items}) != 30:
        raise ValueError("Expected thirty distinct prompts")
    for repeat in range(2):
        for i, row in enumerate(items):
            order = CLIENTS[:: -1 if (i + repeat) % 2 else 1]
            for ordinal, key in enumerate(order):
                yield row, key, repeat, ordinal


def usage():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "cpu_ms": (r.ru_utime + r.ru_stime) * 1000,
        "major": r.ru_majflt,
        "minor": r.ru_minflt,
    }


def delta(a, b):
    return {k: round(a[k] - b[k], 6) for k in b}


def launch(args, text):
    stdin = text.encode()
    if not 0 < len(stdin) < 4096:
        raise ValueError("Expected short input")
    before = usage()
    start = CLOCK()
    with subprocess.Popen(
        args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    ) as proc:
        try:
            if proc.stdin.write(stdin) != len(stdin):
                raise RuntimeError("Incomplete input")
            proc.stdin.close()
            proc.stdin = None
            prefix = bytearray()
            first = None
            while True:
                if not select.select(
                    [proc.stdout], [], [], max(0, 180 - (CLOCK() - start))
                )[0]:
                    raise TimeoutError("No text returned")
                piece = os.read(proc.stdout.fileno(), 4096)
                mark = CLOCK()
                if not piece:
                    break
                if first is None:
                    first = mark
                prefix.extend(piece)
                if prefix.decode("utf8", errors="ignore").strip():
                    break
                if len(prefix) > 65536:
                    raise RuntimeError("No visible text in the initial stream")
            rest, report = proc.communicate(timeout=180)
            end = CLOCK()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise
    if proc.returncode or first is None:
        raise RuntimeError(
            "Local client failed. Check service readiness and run directory."
        )
    cost = delta(usage(), before)
    reply = (prefix + rest).decode()
    log = report.decode()
    early, late = FIRST.findall(log), LAST.findall(log)
    if (
        len(early) != 1
        or len(late) != 1
        or not reply.endswith("\n")
        or not reply.strip()
    ):
        raise RuntimeError("Unexpected client format")
    ((tokens, secs, finish),) = late
    return {
        "first_ms": round(1000 * (first - start), 5),
        "visible_ms": round(1000 * (mark - start), 5),
        "wall_ms": round(1000 * (end - start), 5),
        "reported_visible_ms": int(early[0]),
        "reported_total_ms": round(1000 * float(secs)),
        "reply": reply[:-1],
        "finish": finish,
        "tokens": int(tokens),
        **cost,
    }


def host():
    info = Path("/proc/meminfo").read_text()
    values = [
        int(re.search(name + r":\s*(\d+) kB", info)[1]) // 1024
        for name in ("MemAvailable", "SwapFree")
    ]
    psi = float(Path("/proc/pressure/memory").read_text().split()[1].split("=")[1])
    if values[0] < 2600 or psi > 16:
        raise RuntimeError("Host memory busy")
    return {"available_mib": values[0], "swap_free_mib": values[1], "pressure": psi}


def probe(server, name, task, impl, rep, index):
    from sample import counters
    from track import active, snapshot

    cfg, pid, engine, group = server
    if active(cfg):
        raise RuntimeError("Server in use")
    flags = [
        name,
        "--drafts",
        "4",
        "--seed",
        str(task["seed"]),
        "--max-tokens",
        str(task["limit"]),
        "--no-wait",
    ]
    cmd = ["python3", "-SB", "ask9.py"] if impl == "python" else [str(HERE / "ask")]
    before = counters(cfg)
    pre = snapshot(pid, engine, group)
    now = time.time()
    data = launch(cmd + flags, task["prompt"] + "\n")
    stats = delta(snapshot(pid, engine, group), pre)
    diff = delta(counters(cfg), before)
    if diff["request_prefill_time_seconds_count"] != 1 or active(cfg):
        raise RuntimeError("Cannot isolate this request")
    if diff["draft_tokens"] != 4 * diff["drafts"]:
        raise RuntimeError("Wrong proposal width")
    return dict(
        client=impl,
        rep=rep,
        ordinal=index,
        epoch=now,
        case=task["case"],
        seed=task["seed"],
        limit=task["limit"],
        prompt_sha256=hashlib.sha256(task["prompt"].encode()).hexdigest(),
        proc=stats,
        counts=diff,
        **data,
    )


def main():
    from track import read_config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("name")
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        raise ValueError("Invalid name")
    os.umask(0o077)
    tasks = json.loads((HERE / "inputs.json").read_text())
    queue = list(plan(tasks))
    if any(x["temperature"] != 0.7 for x in tasks):
        raise ValueError("Wrong preset")
    os.chdir(args.directory)
    for path in ("ask9.py", "ready9.py"):
        if (
            hashlib.sha256(Path(path).read_bytes()).hexdigest()
            != (HERE / (path + ".sha256")).read_text().strip()
        ):
            raise RuntimeError("Client does not match installed inventory")
    server = read_config(args.name)
    if server[0].get("profile") != "sprint4" or server[0].get("draft_lengths") != [
        2,
        4,
        6,
        8,
    ]:
        raise ValueError("Expected the measured 4B service")
    for filename, jobs in [
        ("prime", [(PRIME, key, -1, i) for i, key in enumerate(CLIENTS)]),
        ("result", queue),
    ]:
        with (HERE / (filename + ".jsonl")).open("x") as f:
            for j, (item, impl, rep, i) in enumerate(jobs):
                if j % 12 == 0:
                    state = host()
                    print(filename, j, state, flush=True)
                    g = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=temperature.gpu,memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                    )
                    heat, memory = map(float, g.strip().split(","))
                    if heat > 74 or memory > 7100:
                        raise RuntimeError("GPU in use or too hot")
                    state.update(gpu_c=heat, gpu_mib=memory)
                row = probe(server, args.name, item, impl, rep, i)
                print(
                    json.dumps(
                        dict(host=state, **row),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    file=f,
                    flush=True,
                )
        print("Completed", filename, len(jobs), flush=True)


if __name__ == "__main__":
    main()
