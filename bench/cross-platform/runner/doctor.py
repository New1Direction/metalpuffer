"""Checks a Linux machine before the CUDA side of the benchmark runs on it, and says how to fix whatever is missing.

The list follows PufferLib's own build.sh for `./build.sh breakout --cu`:
- nvcc (through ccache, which build.sh calls unconditionally);
- clang;
- curl and tar, to fetch raylib;
- NCCL, in the directories build.sh searches or in the nvidia-nccl-cu12 wheel of `python`;
- the libraries the trainer links: -lcudart -lnccl -lnvidia-ml -lcublas -lcusolver -lcurand -lomp5 -lGL.

Every library is checked by linking a trivial program with it, as the build will.

Sometimes a library is present only under another file name. For example, LLVM's OpenMP runtime is libomp.so.5 while
build.sh asks for -lomp5. The doctor then makes a linker alias in a separate directory and hands it to the build
through LIBRARY_PATH. PufferLib's source and build script are never changed.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MIN_NVCC = (12, 8)  # the first CUDA release that targets sm_120, the RTX 50 series
MIN_PYTHON = (3, 10)
MIN_FREE_DISK = 50 << 30
PLANNED_GPU = "5090"
CUDA_IMAGE_HINT = ("use a machine image with the CUDA 12.8 (or newer) toolkit and a matching driver, such as "
                   "nvidia/cuda:12.8.1-devel-ubuntu24.04")
TOOLS = {"bash": "bash", "git": "git", "curl": "curl", "tar": "tar", "make": "make", "gcc": "gcc", "g++": "g++",
         "clang": "clang", "ccache": "ccache", "nvcc": None, "nvidia-smi": None}  # None: comes with the CUDA image
NCCL_FIX = "apt-get install -y libnccl-dev (from NVIDIA's CUDA repository), or pip install nvidia-nccl-cu12"
# Each library build.sh links: how to get it, the Debian or Ubuntu package that --install-deps may install (None when
# apt cannot provide it on its own), and the file names an alias may point to.
LIBRARIES = {
    "cudart": ("comes with the CUDA toolkit", None, ()),
    "cublas": ("comes with the CUDA toolkit", None, ()),
    "cusolver": ("comes with the CUDA toolkit", None, ()),
    "curand": ("comes with the CUDA toolkit", None, ()),
    "nvidia-ml": ("comes with the NVIDIA driver", None, ("libnvidia-ml.so.1", "libnvidia-ml.so")),
    "nccl": (NCCL_FIX, None, ("libnccl.so.2",)),
    "omp5": ("apt-get install -y libomp-dev", "libomp-dev", ("libomp.so.5", "libomp.so")),
    "GL": ("apt-get install -y libgl1-mesa-dev", "libgl1-mesa-dev", ("libGL.so.1",)),
}
LINK_TEST = "int main(void) { return 0; }\n"


@dataclass
class Machine:
    """What the checks look at. Tests replace it with a fake."""
    system: str
    machine: str
    python: tuple[int, int]
    cuda_home: Path
    nccl_include_dirs: tuple[Path, ...]
    nccl_lib_dirs: tuple[Path, ...]
    alias_search_dirs: tuple[Path, ...]

    def which(self, name: str) -> str | None:
        return shutil.which(name)

    def run(self, cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str]:
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env={**os.environ, **(env or {})})
        except FileNotFoundError:
            return 127, f"{cmd[0]}: not found"
        return done.returncode, done.stdout + done.stderr

    def free_bytes(self, path: Path) -> int:
        existing = next(p for p in (path, *path.parents) if p.exists())
        return shutil.disk_usage(existing).free


def this_machine() -> Machine:
    import platform

    nvcc = shutil.which("nvcc")
    default_home = str(Path(nvcc).resolve().parent.parent) if nvcc else "/usr/local/cuda"
    cuda_home = Path(os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or default_home)
    llvm = tuple(Path(p) for p in sorted(glob.glob("/usr/lib/llvm-*/lib")))
    return Machine(system=platform.system(), machine=platform.machine(), python=sys.version_info[:2],
                   cuda_home=cuda_home,
                   nccl_include_dirs=(Path("/usr/include"), Path("/usr/local/cuda/include")),  # as build.sh
                   nccl_lib_dirs=(Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/local/cuda/lib64")),
                   alias_search_dirs=(Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib64"), Path("/usr/lib"), *llvm,
                                      cuda_home / "lib64", cuda_home / "lib64" / "stubs"))


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    packages: tuple[str, ...] = ()  # apt packages that fix it, for --install-deps


@dataclass(frozen=True)
class Report:
    checks: tuple[Check, ...]
    library_path: list[str]  # directories of linker aliases the build needs in LIBRARY_PATH

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def _platform_checks(m: Machine) -> list[Check]:
    os_ok = m.system == "Linux" and m.machine == "x86_64"
    py_ok = tuple(m.python) >= MIN_PYTHON
    return [Check("os", os_ok, f"{m.system} {m.machine}", "" if os_ok else "run on Linux x86_64 (raylib's build)"),
            Check("python", py_ok, ".".join(map(str, m.python)), "" if py_ok else "install Python 3.10 or newer")]


def _tool_check(m: Machine) -> Check:
    missing = [t for t in TOOLS if m.which(t) is None]
    if not missing:
        return Check("tools", True, "all present")
    packages = sorted({TOOLS[t] for t in missing if TOOLS[t]})
    fixes = [f"apt-get install -y {' '.join(packages)}"] if packages else []
    if any(TOOLS[t] is None for t in missing):
        fixes.append(CUDA_IMAGE_HINT)
    return Check("tools", False, f"missing: {', '.join(missing)}", "; ".join(fixes), tuple(packages))


def _nvcc_check(m: Machine) -> Check:
    _, out = m.run(["nvcc", "--version"])
    found = re.search(r"release (\d+)\.(\d+)", out)
    if not found:
        return Check("nvcc", False, "cannot read nvcc --version", CUDA_IMAGE_HINT)
    version = (int(found.group(1)), int(found.group(2)))
    ok = version >= MIN_NVCC
    return Check("nvcc", ok, f"CUDA {version[0]}.{version[1]}", "" if ok else CUDA_IMAGE_HINT)


def _gpu_checks(m: Machine, allow_other_gpu: bool) -> list[Check]:
    _, out = m.run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"])
    gpus = [line.strip() for line in out.splitlines() if line.strip()]
    if len(gpus) != 1:
        gpu = Check("gpu", False, f"{len(gpus)} GPUs visible: {gpus}", "use a machine with exactly one GPU")
    elif PLANNED_GPU not in gpus[0] and not allow_other_gpu:
        gpu = Check("gpu", False, gpus[0], f"the plan names an RTX {PLANNED_GPU}; pass --allow-other-gpu to run on "
                    "this one, and every result will name it")
    else:
        gpu = Check("gpu", True, gpus[0])
    _, apps = m.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    busy = [line.strip() for line in apps.splitlines() if line.strip()]
    idle = Check("gpu idle", not busy, "; ".join(busy) if busy else "no other process",
                 "stop every other process on the GPU" if busy else "")
    return [gpu, idle]


def _nccl_check(m: Machine) -> Check:
    header = any((d / "nccl.h").exists() for d in m.nccl_include_dirs)
    lib = any((d / n).exists() for d in m.nccl_lib_dirs for n in ("libnccl.so", "libnccl.so.2"))
    if header and lib:
        return Check("nccl", True, "system headers and library")
    rc, _ = m.run(["python", "-c", "import nvidia.nccl"])
    if rc == 0:
        return Check("nccl", True, "the nvidia-nccl-cu12 wheel, which build.sh falls back to")
    return Check("nccl", False, "no nccl.h and libnccl where build.sh looks, and no nvidia.nccl for `python`",
                 NCCL_FIX)


def _link(m: Machine, work: Path, name: str, aliases: Path | None) -> tuple[int, str]:
    src, out = work / "link_test.c", work / "link_test"
    src.write_text(LINK_TEST)
    lib_dirs = [m.cuda_home / "lib64", *[d for d in m.nccl_lib_dirs if d.exists()]]
    env = {"LIBRARY_PATH": str(aliases)} if aliases is not None else None
    return m.run(["cc", str(src), "-o", str(out), *[f"-L{d}" for d in lib_dirs], f"-l{name}"], env)


def _alias_target(m: Machine, candidates: tuple[str, ...]) -> Path | None:
    for directory in m.alias_search_dirs:
        for candidate in candidates:
            if (directory / candidate).exists():
                return directory / candidate
    return None


def _library_checks(m: Machine, work: Path) -> tuple[list[Check], list[str]]:
    aliases = work / "link-aliases"
    checks, used_aliases = [], False
    for name, (provider, package, candidates) in LIBRARIES.items():
        rc, out = _link(m, work, name, None)
        if rc == 0:
            checks.append(Check(f"link -l{name}", True, "links"))
            continue
        target = _alias_target(m, candidates)
        if target is not None:
            aliases.mkdir(parents=True, exist_ok=True)
            alias = aliases / f"lib{name}.so"
            if alias.is_symlink() or alias.exists():
                alias.unlink()
            alias.symlink_to(target)
            rc, out = _link(m, work, name, aliases)
            if rc == 0:
                used_aliases = True
                checks.append(Check(f"link -l{name}", True, f"links through an alias lib{name}.so -> {target}"))
                continue
        checks.append(Check(f"link -l{name}", False, out.strip().splitlines()[-1] if out.strip() else "cannot link",
                            provider, (package,) if package else ()))
    return checks, [str(aliases)] if used_aliases else []


def examine(m: Machine, work: Path, allow_other_gpu: bool = False) -> Report:
    work.mkdir(parents=True, exist_ok=True)
    checks = [*_platform_checks(m), _tool_check(m), _nvcc_check(m), *_gpu_checks(m, allow_other_gpu), _nccl_check(m)]
    library_checks, library_path = _library_checks(m, work)
    free = m.free_bytes(work)
    disk = Check("disk", free >= MIN_FREE_DISK, f"{free / (1 << 30):.0f} GiB free",
                 "" if free >= MIN_FREE_DISK else f"free at least {MIN_FREE_DISK >> 30} GiB")
    return Report(tuple([*checks, *library_checks, disk]), library_path)


def missing_packages(report: Report) -> list[str]:
    """apt packages that fix failed checks: what --install-deps installs."""
    return sorted({p for check in report.checks if not check.ok for p in check.packages})
