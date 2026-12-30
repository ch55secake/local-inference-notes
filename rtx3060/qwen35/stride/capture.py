"""Export just the public timing fields after an isolated server warms up."""

import json
from pathlib import Path

from ready9 import phase


def main():
    cfg = json.loads(Path("look.local").read_text())
    pid = int(Path("look.pid").read_text())
    record = phase(cfg, pid)
    if record["phase"] != "ready" or len(record["probes"]) != 8:
        raise ValueError("Server is not ready.")
    public = {k: record[k] for k in ("phase", "health_s", "warm_s")}
    public["probes"] = [
        {k: r[k] for k in ("mode", "first_ms", "elapsed_ms", "tokens")}
        for r in record["probes"]
    ]
    with Path("look.warm").open("x") as f:
        json.dump(public, f)
    print("Ready after", public["health_s"], "+", public["warm_s"], "s")


if __name__ == "__main__":
    main()
