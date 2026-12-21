"""Optional anonymous staging for an external met4L expert file.

The adapter gets only an inherited descriptor. A crash cannot leave a named
multi-gigabyte file behind. Always stream the exact original model bytes.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
import time
from pathlib import Path

from ..common import Blocked, free_gb, require
from ..monitor import problems, sample


def cache_shard(folder, info, *, reserve=7, beat=None):
    """Hold MACHINE in the caller. Return an open temporary file and its receipt."""
    source = Path(info["file"])
    root = Path(folder)
    start = time.monotonic()
    size = info["size"]
    require(
        source.stat().st_size == size and source.stat().st_mtime_ns == info["mtime"],
        "expert source changed",
    )
    require(reserve >= 4, "scratch reserve")
    if free_gb(root) - size / 2**30 < reserve:
        raise Blocked(
            f"temporary local model needs {size / 2**30:.2f} GiB and {reserve:g} GiB free reserve"
        )
    temp = tempfile.TemporaryFile(dir=root, buffering=0)
    try:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(temp, fcntl.F_NOCACHE, 1)

        def monitor():
            if beat:
                beat()
            if free_gb(root) < reserve:
                raise Blocked("low disk while staging experts")
            reading = sample(root, 0.15, pressure=False)
            trouble = problems(reading, timing=False)
            if trouble:
                raise Blocked(", ".join(trouble))
            return time.monotonic()

        last = monitor()
        data = hashlib.sha256()
        with source.open("rb", buffering=0) as original:
            if hasattr(fcntl, "F_NOCACHE"):
                fcntl.fcntl(original, fcntl.F_NOCACHE, 1)
            while part := original.read(8 * 1024 * 1024):
                if time.monotonic() - last > 5:
                    last = monitor()
                require(
                    free_gb(root) > reserve and temp.write(part) == len(part),
                    "staging limit or short write",
                )
                data.update(part)
        require(
            data.hexdigest() == info["sha256"] and size == temp.tell(), "external model digest mismatch"
        )
        os.fsync(temp.fileno())
        temp.seek(0)
        require(hashlib.file_digest(temp, "sha256").hexdigest() == info["sha256"], "temporary model drift")
        temp.seek(0)
        require(os.fstat(temp.fileno()).st_nlink == 0, "staged file must be anonymous")
        monitor()
        return temp, dict(
            bytes=size,
            sha256=data.hexdigest(),
            reserve_gib=reserve,
            remaining_gib=free_gb(root),
            seconds=time.monotonic() - start,
            anonymous=True,
        )
    except BaseException:
        temp.close()
        raise
