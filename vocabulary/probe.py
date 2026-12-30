"""Paired measurements on an already idle, local Stride server."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

from prefill import query_http
from track import active, read_config, take

HERE = Path(__file__).resolve().parent


def free(cfg):
    names = ("vllm:num_requests_waiting", "vllm:num_requests_running")
    values = {
        line.split("{")[0]: float(line.split()[-1])
        for line in query_http(cfg, "/metrics").splitlines()
        if line.split("{")[0] in names
    }
    if set(values) != set(names) or any(values.values()) or active(cfg):
        raise RuntimeError("The server must be idle")


def run(server, items, save, reverse=False):
    from engine import idle_cooling

    host = read_config(server)
    if host[0].get("profile") != "sprint4":
        raise RuntimeError("Expected the Sprint 4B server")
    free(host[0])
    time.sleep(1)
    free(host[0])
    rows = []
    for i, r in enumerate(items):
        if r["group"] == "new-edits":
            widths = [4, 6] if i % 2 == 0 else [6, 4]
        else:
            widths = [4]
        rows.append((r, list(reversed(widths)) if reverse else widths))
    prime = []
    for t, k in [(0, 6), (0, 4), (0.7, 4)]:
        row = {
            "group": "prime",
            "case": f"prime-{t}-{k}",
            "temperature": t,
            "seed": 192031,
            "cap": 64,
            "prompt": "Write a few lines about a blackbird in an apple tree.",
        }
        prime.append((row, [k]))
    if reverse:
        # Exercise a longer prefill before timing the reversed control.
        for k in (4, 6):
            row = dict(
                prime[1][0],
                case=f"long-{k}",
                prompt="Summarize this Python fragment in two sentences.\n\n"
                + "\n".join(
                    f"cost_{i} = prices[{i}] * quantity[{i}]" for i in range(25)
                ),
            )
            prime.append((row, [k]))
    with save.open("x") as file:
        for item, widths in prime + rows:
            if reverse:
                query = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                )
                if query.split() != [str(host[2])]:
                    raise RuntimeError("Competing GPU usage")
            # The temperature helper reads one file in the process's working directory.
            old = Path.cwd()
            try:
                os.chdir(HERE)
                temp, mem = idle_cooling()
            finally:
                os.chdir(old)
            for order, k in enumerate(widths):
                free(host[0])
                rec = take(
                    host,
                    item["case"] + "-" + str(k),
                    item["prompt"],
                    item["temperature"],
                    item["seed"],
                    item["cap"],
                    False,
                    {"vllm_xargs": {"rake_steps": k}},
                )
                if rec["quick"] or rec["cached"] or not rec["isolated"]:
                    raise ValueError("Invalid measurement")
                counts = rec["counts"]
                if (
                    counts["draft_tokens"] != k * counts["drafts"]
                    or counts["verified_tokens"] != counts["draft_tokens"]
                ):
                    raise ValueError("Unmatched counters")
                rec.update(
                    k=k,
                    ordinal=order,
                    case=item["case"],
                    group=item["group"],
                    block_temp=temp,
                    block_mem=mem,
                    digest=hashlib.sha256(rec.pop("prompt").encode()).hexdigest(),
                )
                print(
                    json.dumps(rec, ensure_ascii=False, separators=(",", ":")),
                    file=file,
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("name")
    parser.add_argument("--groups", default="new-edits,new-code,new-chat")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        raise ValueError("Bad name")
    os.umask(0o077)
    os.chdir(args.directory)
    groups = args.groups.split(",")
    items = [
        r for r in json.loads((HERE / "fresh.json").read_text()) if r["group"] in groups
    ]
    if not items:
        raise ValueError("No tasks selected")
    with (HERE / "samples.gpu").open("x") as out:
        cmd = [
            "stdbuf",
            "-oL",
            "nvidia-smi",
            "--query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks.current.graphics,clocks_event_reasons.sw_thermal_slowdown",
            "--format=csv,noheader,nounits",
            "--loop-ms=500",
        ]
        with subprocess.Popen(cmd, stdout=out) as sampler:
            try:
                until = time.monotonic() + 45
                while (HERE / "samples.gpu").stat().st_size < 1:
                    if sampler.poll() is not None or time.monotonic() > until:
                        raise RuntimeError("No GPU telemetry")
                    time.sleep(0.2)
                run(args.name, items, HERE / "result.jsonl", args.reverse)
            finally:
                sampler.terminate()


if __name__ == "__main__":
    main()
