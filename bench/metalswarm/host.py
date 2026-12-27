"""What the campaign reads from the Mac. No sudo. A probe that cannot be read returns None, never a guess."""

from __future__ import annotations

import fcntl
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(BENCH), str(BENCH / "cross-platform")]
import gpu_foreign  # noqa: E402
from runner import envinfo  # noqa: E402

# Other processes' GPU time as a percent of wall time. The same limits as
# bench/bench.sh: idle clients read two to three times higher while a run saturates the GPU.
QUIET_BEFORE = 9.0
QUIET_DURING = 20.0
SWAP_GROWTH_MB = 256
BASE_COMMIT = "77bf9b61142ba41c947d04859e01f04006e5091d"  # bench/learning/gate.py compares against it


def out(*cmd: str) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30, env={**os.environ, "LC_ALL": "C"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def number(pattern: str, text: str | None) -> float | None:
    m = re.search(pattern, text or "")
    return float(m.group(1)) if m else None


def thermal() -> float | None:
    """macOS thermal pressure, 0 nominal and rising."""
    return number(r"thermalpressurelevel\s+(\d+)", out("notifyutil", "-g", "com.apple.system.thermalpressurelevel"))


def swap_mb() -> float | None:
    return number(r"used = ([\d.]+)M", out("sysctl", "-n", "vm.swapusage"))


def memory_pressure() -> float | None:
    """1 normal, 2 warning, 4 critical."""
    return number(r"(\d+)", out("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))


def gpu_busy() -> float | None:
    return number(r'"Device Utilization %"=(\d+)', out("ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w0"))


def state() -> dict:
    return {"thermal": thermal(), "swap_mb": swap_mb(), "memory_pressure": memory_pressure()}


def facts() -> dict:
    """Enough to say which machine measured something, and nothing that names its owner."""
    cores = number(r'"gpu-core-count" = (\d+)', out("ioreg", "-r", "-c", "AGXAccelerator", "-d", "1", "-w0"))
    memory = number(r"(\d+)", out("sysctl", "-n", "hw.memsize"))
    return {"system": platform.system(), "machine": platform.machine(), "model": out("sysctl", "-n", "hw.model"),
            "chip": out("sysctl", "-n", "machdep.cpu.brand_string"), "gpu_cores": cores and int(cores),
            "memory_gb": memory and round(memory / 2**30), "macos": out("sw_vers", "-productVersion"),
            "compiler": (out("clang", "--version") or "").splitlines()[:1]}


def preflight(allow_battery: bool = False) -> tuple[list[str], list[str]]:
    """(reasons not to start, things worth knowing)."""
    f, stop, note = facts(), [], []
    if f["system"] != "Darwin" or f["machine"] != "arm64":
        return [f"needs an Apple Silicon Mac, this is {f['system']} {f['machine']}"], note
    if f["chip"] != "Apple M4" or f["gpu_cores"] != 10:
        note.append(f"the archived numbers come from a base M4 with 10 GPU cores, this is {f['chip']} with {f['gpu_cores']}. "
                    "Results will be labelled with this machine")
    power = out("pmset", "-g") or ""
    if envinfo.low_power_mode_off(power) is not True:
        stop.append("Low Power Mode is on, or pmset did not report it")
    if "AC Power" not in (out("pmset", "-g", "ps") or "") and not allow_battery:
        stop.append("connect the charger (or pass --battery)")
    s = state()
    if s["thermal"] is None:
        note.append("thermal pressure is not readable, so only cooldowns and the control drift check protect the timing")
    elif s["thermal"] > 0:
        stop.append(f"thermal pressure is already {s['thermal']:g}")
    if s["memory_pressure"] not in (None, 1.0):
        stop.append("macOS reports memory pressure")
    if subprocess.run(["git", "cat-file", "-e", BASE_COMMIT + "^{commit}"], cwd=BENCH, capture_output=True).returncode:
        stop.append("this clone is shallow and the parity gate needs its history: git fetch --unshallow")
    share = idle(5)
    if share["percent"] is None:
        stop.append("GPU use by other processes is not readable")
    elif share["percent"] > QUIET_BEFORE:
        stop.append(f"another process is using the GPU: {share['percent']:.1f}% ({share['top']})")
    return stop, note


def idle(seconds: float) -> dict:
    before, t = gpu_foreign.snapshot(), time.time()
    time.sleep(seconds)
    return foreign(before, gpu_foreign.snapshot(), time.time() - t)


def wait_for_quiet(tries: int = 60) -> bool:
    """Samples two seconds at a time until other processes leave the GPU alone."""
    for _ in range(tries):
        share = idle(2)["percent"]
        if share is not None and share <= QUIET_BEFORE:
            return True
    return False


def foreign(before: dict, after: dict, wall_s: float, own: tuple[str, ...] = ("metalpuffer",)) -> dict:
    """GPU time of every process except the ones named in `own`, as a share of wall time. None if IORegistry gave nothing."""
    if not before or not after:
        return {"percent": None, "top": ""}
    use: dict[str, float] = {}
    for cid, (who, ns) in after.items():
        name = who.split(":", 1)[-1]
        if name not in own:
            use[name] = use.get(name, 0) + ns - before.get(cid, (who, 0))[1]
    top = max(use, key=use.get, default="")
    return {"percent": max(0.0, sum(use.values()) / 1e9 / max(wall_s, 1e-3) * 100), "top": top}


@contextmanager
def exclusive():
    """One timed campaign per machine. Released by the kernel if the process dies."""
    with (Path(tempfile.gettempdir()) / "metalswarm.lock").open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("another campaign is running on this machine") from None
        yield


class Sampler(threading.Thread):
    """GPU busy percent and thermal pressure once a second. For the sustained run
    only: a 0.4 s launch is shorter than one useful sample."""

    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.done, self.start_s = [], threading.Event(), time.monotonic()

    def run(self):
        while not self.done.wait(1.0):
            self.rows.append({"t_s": time.monotonic() - self.start_s, "gpu_busy": gpu_busy(), "thermal": thermal()})

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.join()
