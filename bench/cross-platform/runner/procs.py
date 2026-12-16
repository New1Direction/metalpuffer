"""Running one benchmark process and measuring it from the outside.

Each run is a separate process. The runner records:
- the host wall clock at launch and exit, in the same clock domain as file modification times;
- the monotonic duration;
- the exit status, and why the runner stopped it, if it did;
- the process's own user and system CPU time and peak resident set, from wait4 for that child only.

A watchdog thread enforces the wall limit and an optional guard (memory_guard below). It signals the child with
os.kill and never waits on it, so only the main thread reaps the child, exactly once, in wait4.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

WALL_LIMIT = "wall limit"
SWAP_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}

Guard = Callable[[], "str | None"]


@dataclass(frozen=True)
class RunRecord:
    cmd: list[str]
    cwd: str
    launch_wall: float  # time.time() just before the process starts
    exit_wall: float
    wall_s: float  # monotonic
    returncode: int
    user_cpu_s: float
    sys_cpu_s: float
    max_rss_bytes: int
    timed_out: bool
    killed_reason: str | None  # WALL_LIMIT or a guard's reason; None when the process ended by itself

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def _max_rss_bytes(ru_maxrss: int) -> int:
    return ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024  # Linux reports kilobytes


def run(cmd: list[str], cwd: Path, log_path: Path, timeout_s: float, env: dict[str, str] | None = None,
        guard: Guard | None = None, guard_interval_s: float = 1.0) -> RunRecord:
    """Runs cmd with stdout and stderr to log_path. Stops it at timeout_s, or when guard() returns a reason."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    reaped = threading.Event()
    reasons: list[str] = []
    with log_path.open("wb") as log:
        launch_wall = time.time()
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env)

        def stop(reason: str) -> None:
            with lock:
                if not reaped.is_set() and not reasons:
                    reasons.append(reason)
                    os.kill(proc.pid, signal.SIGKILL)

        def watch() -> None:
            while not reaped.wait(max(0.0, min(guard_interval_s, t0 + timeout_s - time.monotonic()))):
                if time.monotonic() - t0 >= timeout_s:
                    stop(WALL_LIMIT)
                    return
                why = guard() if guard is not None else None
                if why:
                    stop(why)
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        _, status, usage = os.wait4(proc.pid, 0)
        with lock:
            reaped.set()
        wall_s = time.monotonic() - t0
        exit_wall = time.time()
    watcher.join()
    proc.returncode = os.waitstatus_to_exitcode(status)
    reason = reasons[0] if reasons else None
    return RunRecord(cmd=list(cmd), cwd=str(cwd), launch_wall=launch_wall, exit_wall=exit_wall, wall_s=wall_s,
                     returncode=proc.returncode, user_cpu_s=usage.ru_utime, sys_cpu_s=usage.ru_stime,
                     max_rss_bytes=_max_rss_bytes(usage.ru_maxrss), timed_out=reason == WALL_LIMIT,
                     killed_reason=reason)


def parse_swap_used(sysctl_output: str) -> int:
    """Bytes of swap in use, from macOS `sysctl -n vm.swapusage` ("total = 2048.00M  used = 1.50M  free = ...")."""
    match = re.search(r"used = ([0-9.]+)([KMG])", sysctl_output)
    if not match:
        raise ValueError(f"cannot read swap usage from {sysctl_output!r}")
    return int(float(match.group(1)) * SWAP_UNITS[match.group(2)])


def macos_swap_used() -> int:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True).stdout
    return parse_swap_used(out)


def memory_guard(max_swap_growth: int, min_free_disk: int, disk: Path,
                 swap_used: Callable[[], int] = macos_swap_used,
                 free_disk: Callable[[], int] | None = None) -> Guard:
    """Objects when swap grows by more than max_swap_growth since the guard was made, or when free space on disk
    falls below min_free_disk. A run that pushes the machine into swap is not measuring the engine any more, and
    swap on a nearly full disk can fill it."""
    baseline = swap_used()
    read_free = free_disk or (lambda: shutil.disk_usage(disk).free)

    def check() -> str | None:
        grown = swap_used() - baseline
        if grown > max_swap_growth:
            return f"swap grew by {grown / (1 << 30):.2f} GiB during the run"
        free = read_free()
        if free < min_free_disk:
            return f"only {free / (1 << 30):.2f} GiB free on disk"
        return None

    return check
