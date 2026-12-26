#!/usr/bin/env python3
"""Run one command, sample memory while it runs, and stop it before it hurts the Mac.

The trainer reports its own peak footprint and Metal allocation at the end.
This adds what the trainer cannot see: the memory pressure level and swap of
the whole Mac before, during and after the run.
"""
import argparse
import ctypes
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOOTPRINT_LIMIT = 8_000_000_000
SWAP_GROWTH_LIMIT = 500_000_000
PERIOD = 0.1
SETTLE = 2.0
LEVELS = {1: "normal", 2: "warning", 4: "critical"}
RUSAGE_INFO_V0 = 0


class Usage(ctypes.Structure):
    """rusage_info_v0 from <sys/resource.h>."""
    _fields_ = [("uuid", ctypes.c_uint8*16)]+[(name, ctypes.c_uint64) for name in (
        "user", "system", "idle_wakeups", "interrupt_wakeups", "pageins",
        "wired", "resident", "footprint", "start", "exit")]


def sysctl(name):
    return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()


def footprint(pid):
    """Physical footprint of a live process in bytes, or 0 once it has gone."""
    usage = Usage()
    libc = ctypes.CDLL(None)
    return int(usage.footprint) if libc.proc_pid_rusage(pid, RUSAGE_INFO_V0, ctypes.byref(usage)) == 0 else 0


def mac():
    used = re.search(r"used = ([\d.]+)M", sysctl("vm.swapusage"))
    return dict(pressure=int(sysctl("kern.memorystatus_vm_pressure_level")),
                swap=int(float(used.group(1))*2**20))


def watch(command, stdout, cwd=ROOT, timeout=3600):
    """Run the command with its output in a file. Only this child is ever stopped."""
    before = mac()
    samples = [dict(before, footprint=0)]
    stopped = None
    with open(stdout, "wb") as out, tempfile.TemporaryFile() as err:
        launch_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        child = subprocess.Popen(list(map(str, command)), cwd=cwd, stdout=out, stderr=err)
        try:
            while child.poll() is None:
                now = dict(mac(), footprint=footprint(child.pid))
                samples.append(now)
                if now["footprint"] > FOOTPRINT_LIMIT:
                    stopped = "footprint over 8 GB"
                elif now["swap"]-before["swap"] > SWAP_GROWTH_LIMIT:
                    stopped = "swap grew by more than 500 MB"
                elif time.clock_gettime_ns(time.CLOCK_MONOTONIC)-launch_ns > timeout*10**9:
                    stopped = "timeout"
                if stopped:
                    break
                time.sleep(PERIOD)
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
        exit_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        err.seek(0)
        error = err.read().decode(errors="replace").strip()
    time.sleep(SETTLE)
    after = mac()
    return dict(
        rc=child.returncode, stopped=stopped, error=error, launch_ns=launch_ns, exit_ns=exit_ns,
        memory=dict(samples=len(samples), footprint_peak=max(s["footprint"] for s in samples),
                    pressure_before=LEVELS[before["pressure"]],
                    pressure_worst=LEVELS[max(s["pressure"] for s in samples)],
                    pressure_after=LEVELS[after["pressure"]],
                    swap_before=before["swap"], swap_peak=max(s["swap"] for s in samples),
                    swap_after=after["swap"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="a new file for the command's output")
    p.add_argument("command", nargs=argparse.REMAINDER)
    options = p.parse_args()
    if options.out.exists():
        p.error("the output file exists")
    result = watch(options.command, options.out)
    print(json.dumps(result, indent=1))
    sys.exit(result["rc"] or bool(result["stopped"]))


if __name__ == "__main__":
    main()
