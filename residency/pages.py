"""Keep an already warm vLLM worker's clean, mapped library pages in memory.

Linux only. Read file-page presence bits for two named service processes owned
by this user. Never access process memory or store mapping addresses. An
independent read-only mapping holds the same backing pages until close.
"""

import collections
import ctypes
import mmap
import os
import re
import resource
import stat
import struct
import sys
from pathlib import Path

MIB = 2**20
PAGE = os.sysconf("SC_PAGE_SIZE")
SO = re.compile(r"(?:.+[.]so(?:[.][a-zA-Z0-9_-]+)*|python3(?:[.][0-9]+)?)$")
BUDGET = 96 * MIB


def intervals(numbers):
    previous = None
    for number in sorted(numbers):
        if previous is None:
            start = number
        elif previous + 1 != number:
            yield start, previous + 1 - start
            start = number
        previous = number
    if previous is not None:
        yield start, previous + 1 - start


def identity(pid, role):
    base = Path("/proc") / str(int(pid))
    if os.geteuid() == 0 or base.stat().st_uid != os.geteuid():
        raise PermissionError("Run as the unprivileged serving account")
    comm = (base / "comm").read_text().strip()
    if not (comm == "vllm" if role == "api" else comm.startswith("VLLM::Engine")):
        raise ValueError("This helper accepts only the vLLM API and its engine")
    return (
        (base / "stat").read_text().rsplit(")", 1)[1].split()[19],
        (base / "cgroup").read_text(),
    )


def mapped(api, engine):
    if sys.platform != "linux":
        raise OSError("Requires Linux procfs")
    roles = {api: "api", engine: "engine"}
    signature = {pid: identity(pid, role) for pid, role in roles.items()}
    if len(signature) != 2 or signature[api][1] != signature[engine][1]:
        raise ValueError("Expected one vLLM scope")
    pages = collections.defaultdict(set)
    for pid, role in roles.items():
        proc = Path("/proc") / str(pid)
        with (proc / "pagemap").open("rb", buffering=0) as table:
            for line in (proc / "maps").read_text().splitlines():
                parts = line.split(maxsplit=5)
                if len(parts) != 6:
                    continue
                region, perms, offset, device, inode, name = parts
                if (
                    not name.startswith("/")
                    or "w" in perms
                    or "r" not in perms
                    or not SO.fullmatch(Path(name).name)
                ):
                    continue
                left, right = (int(t, 16) for t in region.split("-"))
                if right - left > 2**31 or left % PAGE or right % PAGE:
                    continue
                key = (*[int(t, 16) for t in device.split(":")], int(inode), name)
                cursor = int(offset, 16) // PAGE
                table.seek(left // PAGE * 8)
                # Only bit 63 (present) and bit 61 (file or shared) matter.
                data = table.read((right - left) // PAGE * 8)
                found = {
                    cursor + i
                    for i, (word,) in enumerate(struct.iter_unpack("=Q", data))
                    if (word & (5 << 61)) == (5 << 61)
                }
                if found:
                    pages[key].update(found)
        if identity(pid, role) != signature[pid]:
            raise RuntimeError("The server changed during the scan")
    return dict(pages)


def total(plan):
    return sum(map(len, plan.values())) * PAGE


def available():
    for row in Path("/proc/meminfo").read_text().splitlines():
        if row.startswith("MemAvailable:"):
            return int(row.split()[1]) * 1024
    raise RuntimeError("MemAvailable is missing")


def functions():
    if sys.platform != "linux":
        raise OSError("Requires Linux mmap and mlock")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.mmap.restype = ctypes.c_void_p
    for fun in (libc.mlock, libc.munmap):
        fun.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fun.restype = ctypes.c_int
    return libc


class Hold:
    """Bounded lifetime. Unmapping the helper's views releases the locks."""

    def __init__(self):
        self.lib = functions()
        self.views = []
        self.size = 0
        self.skipped = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        while self.views:
            ptr, n = self.views.pop()
            if self.lib.munmap(ptr, n):
                raise OSError(ctypes.get_errno(), "munmap failed")
        self.size = 0

    def pin(self, plan, budget=BUDGET):
        if self.views:
            raise ValueError("Already pinned")
        limit, _ = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        if limit != resource.RLIM_INFINITY:
            budget = min(budget, limit)
        if not 0 < budget <= BUDGET:
            raise ValueError("Insufficient locked-memory allowance")
        if available() < 2 * 1024 * MIB:
            raise MemoryError("Low available RAM")
        try:
            for (major, minor, inode, name), offsets in plan.items():
                if not SO.fullmatch(Path(name).name) or not Path(name).is_absolute():
                    raise ValueError("Not a library")
                try:
                    fd = os.open(
                        name, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
                    )
                except (FileNotFoundError, PermissionError):
                    self.skipped += len(offsets) * PAGE
                    continue
                try:
                    info = os.fstat(fd)
                    if not stat.S_ISREG(info.st_mode) or (
                        os.major(info.st_dev),
                        os.minor(info.st_dev),
                        info.st_ino,
                    ) != (major, minor, inode):
                        raise ValueError("Library changed")
                    for start, count in intervals(offsets):
                        if start < 0 or (start + count - 1) * PAGE >= info.st_size:
                            raise ValueError("File mapping beyond end")
                        n = min(count, (budget - self.size) // PAGE) * PAGE
                        self.skipped += count * PAGE - n
                        if not n:
                            continue
                        ptr = self.lib.mmap(
                            None, n, mmap.PROT_READ, mmap.MAP_SHARED, fd, start * PAGE
                        )
                        if ptr == ctypes.c_void_p(-1).value:
                            raise OSError(ctypes.get_errno(), "mmap failed")
                        self.views.append((ptr, n))
                        if self.lib.mlock(ptr, n):
                            raise OSError(ctypes.get_errno(), "mlock failed")
                        self.size += n
                finally:
                    os.close(fd)
        except BaseException:
            self.close()
            raise
