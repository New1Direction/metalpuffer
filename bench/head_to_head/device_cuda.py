"""Record runtime library versions on the authorized host, independently of nvcc."""

from __future__ import annotations
import ctypes
import ctypes.util
from pathlib import Path
import shutil
import sys
from common import dump
from machine import get, selected


def runtime():
    nvcc = Path(shutil.which("nvcc")).resolve()
    libdir = nvcc.parent.parent / "lib64"
    result = {}
    for lib, symbols in {
        "cudart": ("cudaRuntimeGetVersion", "cudaDriverGetVersion"),
        "nccl": ("ncclGetVersion",),
    }.items():
        errors = []
        for soname in (
            ctypes.util.find_library(lib),
            str(libdir / f"lib{lib}.so"),
            f"lib{lib}.so",
        ):
            if not soname:
                continue
            try:
                dll = ctypes.CDLL(soname)
                for name in symbols:
                    value = ctypes.c_int()
                    rc = getattr(dll, name)(ctypes.byref(value))
                    result[name] = {
                        "returncode": rc,
                        "version": value.value if rc == 0 else None,
                    }
                break
            except (OSError, AttributeError) as exc:
                errors.append(type(exc).__name__)
        else:
            result[lib] = {"unavailable": errors}
    result["limits"] = selected(
        get("nvidia-smi", "-q", "-d", "POWER,TEMPERATURE,PERFORMANCE"),
        r"Slowdown|Power Limit|Thermal|Temperature|Power Cap|Power Draw|Performance State",
    )
    policy = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if policy.is_file():
        result["cpu_governor"] = policy.read_text().strip()
    return result


if __name__ == "__main__":
    dump(sys.argv[1], runtime())
