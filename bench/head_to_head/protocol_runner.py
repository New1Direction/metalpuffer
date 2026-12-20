"""Run a fresh study on one local host, or check sources without running a GPU."""

from __future__ import annotations
import argparse
import datetime
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from common import (
    BUILD,
    HERE,
    MANIFESTS,
    RAW,
    capture,
    dump,
    read,
    require,
    sha,
    source_check,
)
from machine import machine, utc
from package_evidence import pack
from train import clean

PY = sys.executable


def checkout():
    """Fetch into a new local directory. Never reset a supplied checkout."""
    ref = read(MANIFESTS / "sources.json")["pufferlib"]
    up = Path(
        os.environ.get("PUFFERLIB", HERE / "work" / ("upstream-" + ref["head"][:12]))
    ).resolve()
    if not up.exists():
        up.mkdir(parents=True)
        for command in (
            ["init", "-q"],
            ["remote", "add", "origin", ref["repository"]],
            ["fetch", "--depth=1", "origin", ref["head"]],
            ["checkout", "-q", "--detach", "FETCH_HEAD"],
        ):
            subprocess.run(["git", *command], cwd=up, check=True, timeout=1200)
    os.environ["PUFFERLIB"] = str(up)


def prepare_environment(engine):
    # Save no inherited run, profiler, compiler or training overrides.
    excluded = {
        "NVCC_EXTRA",
        "NVCC",
        "MODE",
        "PRECISION",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "CPPFLAGS",
        "MAKEFLAGS",
        "CC",
        "CXX",
        "CUDA_CACHE_PATH",
    }
    for key in list(os.environ):
        if key.startswith(("MP_", "H2H_")) or key in excluded:
            del os.environ[key]
    os.environ.update(PYTHONUNBUFFERED="1", LC_ALL="C")
    if engine == "cuda":
        checkout()
        os.environ.update(NVCC_ARCH="native", CCACHE_DISABLE="1")
    source_check(engine)
    if engine == "cuda":
        clean_tree = capture(
            "git",
            "ls-files",
            "--others",
            "--",
            "config",
            "src",
            "vendor",
            "ocean",
            "resources",
            cwd=Path(os.environ["PUFFERLIB"]),
        )
        require(not clean_tree, "unexpected untracked PufferLib build inputs")


def preflight(engine):
    require(sys.version_info >= (3, 10), "Python 3.10+ required")
    commands = ["make", "git", "cc", "c++"]
    if engine == "metal":
        require(
            platform.system() == "Darwin" and platform.machine() == "arm64",
            "native macOS arm64 required",
        )
        commands.extend(["clang++", "xcrun", "caffeinate"])
    else:
        require(
            platform.system() == "Linux" and platform.machine() == "x86_64",
            "use Linux x86_64",
        )
        commands.extend(
            ["clang", "curl", "tar", "ccache", "nvcc", "nvidia-smi", "gcc", "g++"]
        )
    for cmd in commands:
        require(shutil.which(cmd), f"missing tool {cmd}")
    host = machine(engine)
    if engine == "metal":
        require(
            host["soc"] == "Apple M4"
            and host["physical_bytes"] == 16 * 2**30
            and "Total Number of Cores: 10" in host["gpu"],
            "expected base 16 GiB M4, 10-core GPU",
        )
    else:
        require(
            "RTX 5090" in host["gpu"]
            and "Laptop" not in host["gpu"]
            and len(host["gpu"].splitlines()) == 2
            and host["visible"] in ("all", "0"),
            "use one desktop RTX 5090 as device 0 (nvidia-smi and CUDA)",
        )
    return host


class Block:
    def __init__(self, out):
        self.out = out
        self.steps = []
        self.name = None

    def run(self, name, *argv):
        self.name = name
        record = {
            "name": name,
            "start": utc(),
            "command": [clean(str(s), self.out) for s in argv],
        }
        self.steps.append(record)
        dump(self.out / "stages.json", self.steps)
        print(utc(), name, flush=True)
        start = time.monotonic()
        rc = None
        try:
            with (self.out / (name + ".log")).open("x") as log:
                with subprocess.Popen(
                    argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=HERE,
                    text=True,
                    errors="replace",
                ) as p:
                    for line in p.stdout:
                        sanitized = clean(line, self.out)
                        log.write(sanitized)
                        print(sanitized, end="", flush=True)
                    rc = p.wait()
                    if rc:
                        raise RuntimeError(f"{name} exited {rc}")
        finally:
            record.update(seconds=time.monotonic() - start, ended=utc(), exit=rc)
            dump(self.out / "stages.json", self.steps)


def execute(engine, out):
    out.mkdir(exist_ok=False, parents=True)
    blocks = Block(out)
    run = blocks.run
    try:
        host = preflight(engine)
        dump(out / "hardware.json", host)
        prepare_environment(engine)
        pins = read(MANIFESTS / "sources.json")
        dump(
            out / "sources.json",
            {
                "pin": pins,
                "benchmark_commit": capture("git", "rev-parse", "HEAD"),
                "native_overlay": {
                    str(f.relative_to(HERE)): sha(f)
                    for pat in ("*.py", "*.sh", "native/*")
                    for f in HERE.glob(pat)
                    if f.is_file()
                },
            },
        )
        if engine == "cuda":
            run("runtime", PY, "device_cuda.py", out / "runtime.json")
        run("parity", "bash", "verify_parity.sh", engine, out)
        run("scoring-build", "bash", "build_eval.sh")
        run("scoring-test", PY, "fixtures.py", out / "fixtures")
        if engine == "metal":
            run("training-build", "bash", "build_m4.sh")
            run("diagnostic-build", "bash", "build_diagnostic.sh")
            run("profile-build", "bash", "build_profile.sh")
            run("sampler-build", "bash", "build_sampler.sh")
        else:
            run("training-build", PY, "cuda_build.py")
            shutil.copyfile(BUILD / "cuda_sources.json", out / "cuda_sources.json")
            run(
                "instrumentation-test",
                PY,
                "stock_check.py",
                out / "instrumentation.json",
            )
        run("update", PY, "diagnostic.py", engine, out / "diagnostic")
        for phase in ("smoke", "tuning", "confirm", "thermal"):
            try:
                run(phase, PY, "session.py", engine, phase, "--out", out)
            finally:
                if (out / phase / "plan.json").exists():
                    from failures import retain

                    retain(out, engine, phase)
        run("resources", PY, "micro.py", engine, out, out / "components")
        run("native-sampler", PY, "sampler.py", engine, out, out / "sampler")
        run(
            "verify",
            PY,
            "verify.py",
            "--" + engine,
            out,
            "--output",
            out / "integrity.json",
        )
        extra = []
        if engine == "metal":
            run(
                "historical-environment",
                PY,
                "replay_history.py",
                out,
                out / "historical",
            )
            run("rescore", PY, "rescore.py", "metal", out, out / "rescored")
            extra = ["--metal-rescore", out / "rescored"]
        run(
            "statistics",
            PY,
            "analyze.py",
            "--" + engine,
            out,
            "--out",
            out / "derived",
            "--charts",
            out / "charts",
            *extra,
        )
        dump(
            out / "outcome.json",
            {"complete": True, "backend": engine, "fresh_single_system_only": True},
        )
    except BaseException as exc:
        verdict = {
            "complete": False,
            "backend": engine,
            "stage": blocks.name or "preflight",
            "error": clean(str(exc), out),
            "eligible": False,
        }
        if blocks.name == "parity":
            verdict["classification"] = (
                "non-equivalent or incomplete replay, no training results"
            )
        dump(out / "outcome.json", verdict)
        # Supplemental control after the irrevocable failure. Never resume training.
        if (
            engine == "cuda"
            and blocks.name == "parity"
            and (out / "parity.json").is_file()
        ):
            try:
                run("host-control", PY, "cuda_control.py", out)
            except Exception as diag:
                dump(
                    out / "control-error.json",
                    {"error": clean(str(diag), out), "eligible": False},
                )
        raise
    finally:
        pack(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["metal", "cuda"])
    p.add_argument("--out", type=Path, help="new folder, never overwritten")
    p.add_argument(
        "--source-only",
        action="store_true",
        help="validate clean checkouts and CUDA source generation without compilation or results",
    )
    args = p.parse_args()
    if args.source_only:
        require(args.out is None, "no result folder in source-only mode")
        prepare_environment(args.engine)
        if args.engine == "cuda":
            subprocess.run([PY, "cuda_build.py", "--source-only"], check=True, cwd=HERE)
        print(
            "Source checks complete. No hardware or performance validation performed."
        )
        return
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (args.out or HERE / "work" / (args.engine + "-" + stamp)).resolve()
    require(
        not out.is_relative_to(RAW),
        "use a fresh result folder outside archived raw data",
    )
    execute(args.engine, out)


if __name__ == "__main__":
    main()
