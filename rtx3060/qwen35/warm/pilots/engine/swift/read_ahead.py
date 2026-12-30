"""Read the first checkpoint bytes while vLLM imports its libraries."""

import os
import sys
import time
from pathlib import Path


def available():
    return (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        * 1024
    )


def read_first(folder, parent, budget):
    start = time.monotonic()
    buf = bytearray(4 << 20)
    done = 0
    if os.getppid() != parent or available() < (6 << 30):
        print("Skipping checkpoint read-ahead.", flush=True)
        return
    for shard in sorted(Path(folder).glob("model-*-of-*.safetensors"))[:2]:
        if done >= budget:
            break
        with shard.open("rb", buffering=0) as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
            while done < budget and os.getppid() == parent:
                if available() < (5 << 30) or time.monotonic() - start > 21:
                    print(
                        f"Stopped early after reading {done / 2**20:.1f} MiB.",
                        flush=True,
                    )
                    return
                n = f.readinto(memoryview(buf)[: min(len(buf), budget - done)])
                if not n:
                    break
                done += n
    print(
        f"Read-ahead {done / 2**20:.1f} MiB in {time.monotonic() - start:.2f} s.",
        flush=True,
    )


if __name__ == "__main__":
    try:
        read_first(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) << 20)
    except (OSError, ValueError, IndexError) as e:
        print(f"Skipping read-ahead, {e}.", flush=True)
