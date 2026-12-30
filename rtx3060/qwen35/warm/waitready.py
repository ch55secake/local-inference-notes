"""Record the warmup marker and leave the credentials inside the launcher."""

import json
import sys
import time
from pathlib import Path

name = sys.argv[1]
base = Path(name + ".local").resolve().parent
sys.path.insert(0, str(base))
import ready9

cfg = json.loads((base / (name + ".local")).read_text())
pid = int((base / (name + ".pid")).read_text())
start = time.monotonic()
state = ready9.wait(base, name, cfg, pid, 500.0)
assert state["phase"] == "ready" and ready9.health(cfg["port"])
state["observed_wait_s"] = round(time.monotonic() - start, 4)
out = Path(name + ".warm")
with out.open("x") as fp:
    print(json.dumps(state), file=fp)
print(state, flush=True)
