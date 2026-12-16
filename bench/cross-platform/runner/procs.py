"""Running one benchmark process and measuring it from the outside.

Each run is a separate process. The runner records:
- the host wall clock at launch and exit, in the same clock domain as file modification times;
- the monotonic duration;
- the exit status, and why the runner stopped it, if it did;
- the process's own user and system CPU time and peak resident set, from wait4 for that child only;
- on macOS, the process's lifetime peak physical footprint, from the kernel. The resident set leaves out memory the
  GPU driver maps for the process, so on Apple silicon it misses Metal buffers: a MetalPuffer run with 2.3 GiB of
  buffers peaks at about 60 MiB resident. The footprint counts them.

A watchdog thread enforces the wall limit and an optional guard (memory_guard below). It signals the child with
os.kill and never waits on it. The main thread waits for the child to exit without reaping it, reads its footprint,
then reaps it, exactly once, in wait4. Until then its pid cannot be reused, so a late signal cannot reach another
process.
"""

from __future__ import annotations

import ctypes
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

# struct rusage_info_v4 (<sys/resource.h>): a 16-byte uuid, then 64-bit counters. ri_lifetime_max_phys_footprint is
# the 29th counter.
RUSAGE_INFO_V4 = 4
RUSAGE_V4_COUNTERS = 35
LIFETIME_MAX_PHYS_FOOTPRINT = 2 + 28  # index in 64-bit words, counting the uuid as two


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
    peak_footprint_bytes: int | None  # macOS: lifetime peak physical footprint; None elsewhere
    timed_out: bool
    killed_reason: str | None  # WALL_LIMIT or a guard's reason; None when the process ended by itself

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def _max_rss_bytes(ru_maxrss: int) -> int:
    return ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024  # Linux reports kilobytes


def darwin_peak_footprint(pid: int) -> int:
    """The lifetime peak physical footprint of a process, live or exited but not yet reaped (macOS)."""
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = (ctypes.c_uint64 * (2 + RUSAGE_V4_COUNTERS))()
    if libproc.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(RUSAGE_INFO_V4), ctypes.byref(info)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"proc_pid_rusage({pid}): {os.strerror(err)}")
    return int(info[LIFETIME_MAX_PHYS_FOOTPRINT])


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
        os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)  # exited, not yet reaped
        footprint = None
        if sys.platform == "darwin":
            try:
                footprint = darwin_peak_footprint(proc.pid)
            except OSError as err:  # recorded as unknown; the child is still reaped and its run recorded
                print(f"procs: peak footprint unavailable: {err}", file=sys.stderr)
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
                     max_rss_bytes=_max_rss_bytes(usage.ru_maxrss), peak_footprint_bytes=footprint,
                     timed_out=reason == WALL_LIMIT,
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


def parse_meminfo_swap_used(meminfo: str) -> int:
    """Bytes of swap in use, from Linux /proc/meminfo (SwapTotal - SwapFree, in kB)."""
    fields = dict(re.findall(r"^(SwapTotal|SwapFree):\s+(\d+) kB", meminfo, re.M))
    if len(fields) != 2:
        raise ValueError("cannot read SwapTotal and SwapFree from /proc/meminfo")
    return (int(fields["SwapTotal"]) - int(fields["SwapFree"])) * 1024


def linux_swap_used() -> int:
    return parse_meminfo_swap_used(Path("/proc/meminfo").read_text())


def swap_reader() -> Callable[[], int]:
    return macos_swap_used if sys.platform == "darwin" else linux_swap_used


def memory_guard(max_swap_growth: int, min_free_disk: int, disk: Path,
                 swap_used: Callable[[], int] | None = None,
                 free_disk: Callable[[], int] | None = None) -> Guard:
    """Objects when swap grows by more than max_swap_growth since the guard was made, or when free space on disk
    falls below min_free_disk. A run that pushes the machine into swap is not measuring the engine any more, and
    swap on a nearly full disk can fill it."""
    read_swap = swap_used or swap_reader()
    baseline = read_swap()
    read_free = free_disk or (lambda: shutil.disk_usage(disk).free)

    def check() -> str | None:
        grown = read_swap() - baseline
        if grown > max_swap_growth:
            return f"swap grew by {grown / (1 << 30):.2f} GiB during the run"
        free = read_free()
        if free < min_free_disk:
            return f"only {free / (1 << 30):.2f} GiB free on disk"
        return None

    return check
