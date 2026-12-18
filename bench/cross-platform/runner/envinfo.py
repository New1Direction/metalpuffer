"""What a benchmark ran on: hardware, OS, power settings, drivers, compilers and revisions.

Every probe is recorded with its command and output, or the error it raised. A missing tool is recorded as missing,
never guessed.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROBE_TIMEOUT_S = 30.0
# Lines that say which machine this is rather than what it is. A session's records may be shared, so they are
# never kept.
IDENTIFYING = ("serial number", "hardware uuid", "provisioning udid", "gpu uuid")


def probe(cmd: list[str], cwd: Path | None = None) -> dict:
    if shutil.which(cmd[0]) is None:
        return {"cmd": cmd, "missing": True}
    try:
        done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        return {"cmd": cmd, "error": repr(e)}
    return {"cmd": cmd, "returncode": done.returncode, "stdout": done.stdout.strip(), "stderr": done.stderr.strip()}


def redacted(text: str) -> str:
    """text without the lines that identify one particular machine (IDENTIFYING)."""
    return "\n".join(line for line in text.splitlines() if not any(k in line.lower() for k in IDENTIFYING))


def _redacted_probe(cmd: list[str]) -> dict:
    out = probe(cmd)
    return {**out, "stdout": redacted(out["stdout"])} if "stdout" in out else out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state(repo: Path) -> dict:
    return {
        "commit": probe(["git", "rev-parse", "HEAD"], repo).get("stdout"),
        "branch": probe(["git", "rev-parse", "--abbrev-ref", "HEAD"], repo).get("stdout"),
        "status_porcelain": probe(["git", "status", "--porcelain", "--untracked-files=no"], repo).get("stdout"),
    }


def common() -> dict:
    return {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "uname": probe(["uname", "-srvm"]),  # not -a, whose host name identifies the machine
    }


def macos() -> dict:
    return {
        **common(),
        "sw_vers": probe(["sw_vers"]),
        "hardware": _redacted_probe(["system_profiler", "SPHardwareDataType", "SPDisplaysDataType"]),
        "cpu_brand": probe(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cores": probe(["sysctl", "-n", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"]),
        "memsize": probe(["sysctl", "-n", "hw.memsize"]),
        "pmset": probe(["pmset", "-g"]),
        "power_source": probe(["pmset", "-g", "ps"]),
        "thermal": probe(["pmset", "-g", "therm"]),
        "clang": probe(["clang", "--version"]),
        "xcrun_metal": probe(["xcrun", "-sdk", "macosx", "metal", "--version"]),
        "gpu_processes_hint": probe(["ps", "-axco", "pid,comm"]),  # names only: a path can show the home folder
    }


def linux_cuda() -> dict:
    return {
        **common(),
        "os_release": probe(["cat", "/etc/os-release"]),
        "cpu": probe(["lscpu"]),
        "memory": probe(["free", "-b"]),
        "nvidia_smi": probe(["nvidia-smi"]),
        "nvidia_smi_q": _redacted_probe(["nvidia-smi", "-q"]),
        "nvidia_smi_csv": probe(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id,power.limit,"
                                 "power.default_limit,clocks.max.sm,clocks.max.mem,persistence_mode,ecc.mode.current,"
                                 "memory.total", "--format=csv"]),
        "nvcc": probe(["nvcc", "--version"]),
        "gcc": probe(["gcc", "--version"]),
        "clang": probe(["clang", "--version"]),
        "gpu_processes": probe(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"]),
    }


def low_power_mode_off(pmset_output: str) -> bool | None:
    """True if pmset reports lowpowermode 0; None if pmset does not report it."""
    for line in pmset_output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "lowpowermode":
            return parts[1] == "0"
    return None
