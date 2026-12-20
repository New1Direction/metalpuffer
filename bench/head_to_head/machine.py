"""Gather benchmark-relevant configuration without machine or account identifiers."""

from __future__ import annotations

import datetime
import os
import platform
import re
import subprocess
import sys

from common import BUILD, CONFIG, HERE, MANIFESTS, ROOT, capture, read, require, sha


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def get(*args):
    try:
        return capture(*args)
    except (OSError, subprocess.SubprocessError):
        return ""


def selected(s, pattern):
    return [line.strip() for line in s.splitlines() if re.search(pattern, line)]


def machine(backend):
    result = {
        "utc": utc(),
        "arch": platform.machine(),
        "kernel": platform.release(),
        "python": sys.version,
        "logical_cpus": os.cpu_count(),
    }
    if backend == "metal":
        summary = get("system_profiler", "SPDisplaysDataType")
        vm = get("vm_stat")
        pages = {k: int(v) for k, v in re.findall(r"^([\w ]+):\s+(\d+)\.", vm, re.M)}
        size = int(get("sysctl", "-n", "hw.pagesize"))
        drivers = get("kmutil", "showloaded", "--list-only")
        result.update(
            os=get("sw_vers"),
            model=get("sysctl", "-n", "hw.model"),
            soc=get("sysctl", "-n", "machdep.cpu.brand_string"),
            cpu_cores_by_level=[
                get("sysctl", "-n", f"hw.perflevel{i}.physicalcpu") for i in (0, 1)
            ],
            physical_bytes=int(get("sysctl", "-n", "hw.memsize")),
            free_bytes=size * pages.get("Pages free", 0),
            inactive_bytes=size * pages.get("Pages inactive", 0),
            speculative_bytes=size * pages.get("Pages speculative", 0),
            swap=get("sysctl", "-n", "vm.swapusage"),
            gpu=selected(
                summary, r"Chipset Model:|Total Number of Cores:|Metal Support:"
            ),
            driver=re.findall(
                r"com\.apple\.(?:AGX\w+|iokit\.IOGPUFamily)\s+\([\d.]+\)", drivers
            ),
            sdk=get("xcrun", "--show-sdk-version"),
            clang=get("clang++", "--version").splitlines()[:2],
            system_power=get("pmset", "-g", "batt").splitlines()[:1],
            thermal=get("pmset", "-g", "therm"),
            power_modes=selected(
                get("pmset", "-g", "custom"), r"lowpowermode|highpowermode|powermode"
            ),
        )
    else:
        gpu = get(
            "nvidia-smi",
            "--format=csv",
            "--query-gpu=index,name,driver_version,compute_cap,memory.total,memory.free,"
            "power.limit,power.draw,temperature.gpu,clocks.sm,clocks.mem,pstate",
        )
        result.update(
            os=selected(get("cat", "/etc/os-release"), "^PRETTY_NAME="),
            cpu=selected(get("lscpu"), "^Model name:|^Socket|^Thread|^Core"),
            ram=selected(
                get("cat", "/proc/meminfo"), "^MemTotal|^MemAvailable|^SwapFree"
            ),
            gpu=gpu,
            cuda=get("nvcc", "--version"),
            host_cc=get("gcc", "--version").splitlines()[:1],
            smi=selected(get("nvidia-smi"), "CUDA Version:"),
            nccl=get("pkg-config", "--modversion", "nccl"),
            visible=os.environ.get("CUDA_VISIBLE_DEVICES", "all")
            if "GPU-" not in os.environ.get("CUDA_VISIBLE_DEVICES", "")
            else "UUID selector",
        )
    return result


def artifacts(backend):
    paths = [
        CONFIG / f
        for f in ("arms.json", "parity.json", "protocol.json", "inference.gz")
    ]
    paths.extend(
        [
            HERE / "BENCHMARK_PLAN.md",
            HERE / "AMENDMENTS.md",
            MANIFESTS / "sources.json",
            BUILD / "trace_cpu",
            BUILD / "shard",
        ]
    )
    paths.extend(
        HERE / file
        for file in (
            "design.py",
            "session.py",
            "power.py",
            "train.py",
            "prepare.py",
            "policy_trace.py",
            "evaluate.py",
            "native/boundary.hpp",
        )
    )
    if backend == "metal":
        paths.extend(
            [
                BUILD / "power",
                BUILD / "trace_metal",
                BUILD / "cpu_mingru.mm",
                HERE / "native/lag.hpp",
                BUILD / "reference_breakout.metal",
                ROOT / "metalpuffer",
                BUILD / "libm.bin",
                HERE / "build_m4.sh",
            ]
        )
        paths.extend(
            BUILD / m / f
            for m in ("matched", "native")
            for f in ("trainer", "ppo.mm", "main.mm")
        )
    else:
        paths.extend(
            BUILD / "cuda" / f
            for f in ("src/pufferl.cu", "puffer_matched", "puffer_native")
        )
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def environment_gate(backend, directory):
    from parity import validate
    from canonical import enforce

    enforce(backend, directory)

    reports = {}
    names = ("numeric1", "fp32", "inline") if backend == "metal" else ("parity",)
    for name in names:
        file = directory / (name + ".json")
        d = read(file)
        require(
            d["pass"] and d["backend"] == backend and validate(d),
            "failed parity: " + name,
        )
        if backend == "metal":
            require(
                d["plugin"] == sha(BUILD / "reference_breakout.metal"),
                "untested Metal environment",
            )
            require(
                d["obs"] == ("fp32" if name == "fp32" else "fp16")
                and bool(d.get("jit_inliner")) == (name == "inline"),
                "wrong parity precision/path",
            )
            require(
                sha(BUILD / "libm.bin") == read(BUILD / "libm.json")["sha256"],
                "wrong libm",
            )
        reports[name] = sha(file)
    return reports
