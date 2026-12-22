"""Sample OS counters between trials. No privileged services or OS settings."""

from __future__ import annotations

import contextlib
import ctypes as ct
import math
import os
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

from .common import Blocked, clean_env, free_gb


def capture(*args):
    try:
        return subprocess.run(
            args, capture_output=True, text=True, env=clean_env(), timeout=8, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def thermal():
    try:
        ct.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ct.CDLL("/usr/lib/libobjc.A.dylib")

        def send(obj, selector, result):
            func = ct.CFUNCTYPE(result, ct.c_void_p, ct.c_void_p)(("objc_msgSend", objc))
            return func(obj, objc.sel_registerName(selector))

        for fn in (objc.objc_getClass, objc.sel_registerName):
            fn.argtypes = [ct.c_char_p]
            fn.restype = ct.c_void_p
        info = send(objc.objc_getClass(b"NSProcessInfo"), b"processInfo", ct.c_void_p)
        if info:
            return ("nominal", "fair", "serious", "critical")[send(info, b"thermalState", ct.c_long)]
    except (IndexError, AttributeError, OSError):
        pass
    return None


def cpu_ticks():
    try:
        syscalls = ct.CDLL("/usr/lib/libSystem.B.dylib")
        ticks = (ct.c_uint * 4)()
        size = ct.c_uint(4)
        if not syscalls.host_statistics(syscalls.mach_host_self(), 3, ticks, ct.byref(size)):
            return tuple(ticks)
    except (AttributeError, OSError):
        pass
    return None


def cpu_percent(before, after):
    if before and after:
        delta = [(b - a) % (2**32) for a, b in zip(before, after)]
        if sum(delta):
            return round(100 * (1 - delta[2] / sum(delta)), 1)
    return None


def gpu_percent():
    data = capture("/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-d", "1")
    found = re.search(r'"Device Utilization %"\s*=\s*(\d+)', data)
    return int(found[1]) if found else None


def vm():
    raw = capture("/usr/bin/vm_stat")
    values = {k.rstrip(":"): int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", raw, re.M)}
    pages = re.search(r"page size of (\d+)", raw)
    if not pages:
        return {}
    scale = int(pages[1]) / 2**20
    available = sum(values.get("Pages " + k, 0) for k in ("free", "inactive", "speculative"))
    return dict(
        available_mb=round(available * scale),
        free_mb=round(values["Pages free"] * scale),
        compressor_mb=round(values.get("Pages occupied by compressor", 0) * scale),
        swapouts=values.get("Swapouts"),
        swapins=values.get("Swapins"),
        pageouts=values.get("Pageouts"),
    )


def memory_pressure():
    value = capture("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    return {"1": "normal", "2": "warning", "4": "critical"}.get(value)


def metal_device():
    try:
        lib = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        lib.MTLCreateSystemDefaultDevice.restype = ct.c_void_p
        return bool(lib.MTLCreateSystemDefaultDevice())
    except (OSError, AttributeError):
        return False


def hardware():
    import json

    raw = capture("/usr/sbin/system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json")
    sysinfo = json.loads(raw or "{}")
    hw = (sysinfo.get("SPHardwareDataType") or [{}])[0]
    gpu = (sysinfo.get("SPDisplaysDataType") or [{}])[0]
    return dict(
        chip=hw.get("chip_type"),
        machine=hw.get("machine_model"),
        memory=hw.get("physical_memory"),
        gpu=gpu.get("sppci_model"),
        gpu_cores=gpu.get("sppci_cores"),
        cpus=os.cpu_count(),
        architecture=platform.machine(),
        os=platform.mac_ver()[0],
        build=capture("sw_vers", "-buildVersion"),
        compiler=capture("clang", "--version").split("\n")[0],
        python=sys.version.split()[0],
        git=capture("git", "--version"),
    )


def sample(root, interval=0.25, pressure=True):
    a = cpu_ticks()
    start = vm()
    gpu = gpu_percent()
    time.sleep(interval)
    b = cpu_ticks()
    stop = vm()
    end_gpu = gpu_percent()
    used = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    swapped = None
    if stop.get("swapouts") is not None and start.get("swapouts") is not None:
        swapped = stop["swapouts"] - start["swapouts"]
    return dict(
        at=time.time(),
        cpu=cpu_percent(a, b),
        gpu=end_gpu,
        gpu_before=gpu,
        thermal=thermal(),
        disk_gb=round(free_gb(root), 2),
        energy_j=None,
        peak_child_mb=round(used / 2**20, 1) if sys.platform == "darwin" else None,
        swapout_delta=swapped,
        pressure=memory_pressure() if pressure else None,
        load=load,
        **stop,
    )


def problems(sample, *, timing):
    def measured(field):
        n = sample.get(field)
        return type(n) in (float, int) and math.isfinite(n) and n >= 0

    issues = []
    if sample.get("thermal") in ("serious", "critical") or timing and sample.get("thermal") != "nominal":
        issues.append("thermal state " + str(sample.get("thermal")))
    if not measured("disk_gb") or sample["disk_gb"] < 3:
        issues.append("less than 3 GiB free")
    if (
        sample.get("pressure") in ("critical", "warning")
        or not measured("available_mb")
        or sample["available_mb"] < 1200
    ):
        issues.append("memory pressure")
    if sample.get("swapout_delta") or (timing and not measured("swapout_delta")):
        issues.append("swap activity or missing swap counters")
    if timing:
        for k, cap in (("cpu", 20), ("gpu_before", 10), ("gpu", 10)):
            if not measured(k) or sample[k] > cap:
                issues.append(f"{k} occupancy {sample.get(k)}")
    return issues


def quiet(root, *, timing=True, observe=None):
    # Two independent samples keep the gate closed on a single brief lull.
    for _ in range(2 if timing else 1):
        reading = sample(root, 0.35)
        if observe:
            observe(reading)
        issues = problems(reading, timing=timing)
        if issues:
            raise Blocked(", ".join(issues))
    return reading


@contextlib.contextmanager
def prevent_sleep():
    """An assertion scoped to the current worker process only."""
    child = None
    if Path("/usr/bin/caffeinate").is_file():
        child = subprocess.Popen(
            ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
            env=clean_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    try:
        yield
    finally:
        if child is not None:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
