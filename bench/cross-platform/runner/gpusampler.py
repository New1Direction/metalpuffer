"""Samples the GPU with nvidia-smi while a run trains, and integrates power into energy.

During each CUDA run, two nvidia-smi loops write CSV files in the run directory:
- the board, every 100 ms: power, clocks, utilization, memory, temperature and throttle reasons;
- the processes on the GPU, every second: pid and device memory.

Each line keeps nvidia-smi's own timestamp, and gains the host time it arrived (time.time(), the clock procs.run uses
for launch and exit). The first line records the host's UTC offset, which nvidia-smi's local timestamps need. Where
it is installed, stdbuf makes nvidia-smi write each line at once, so arrival times follow sample times closely.

Board power is the scope of every energy figure from these files. It is not comparable to package power on Apple
silicon (BENCHMARK_PLAN.md, section 8).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

GPU_FIELDS = ("timestamp", "power.draw", "power.limit", "clocks.sm", "clocks.mem", "utilization.gpu",
              "utilization.memory", "memory.used", "memory.total", "temperature.gpu", "pstate",
              "clocks_event_reasons.active")
FALLBACKS = {"clocks_event_reasons.active": "clocks_throttle_reasons.active"}  # the name before driver 535
APP_FIELDS = ("pid", "used_memory")
MISSING = {"[N/A]", "N/A", "[Not Supported]", "Not Supported", ""}
STOP_TIMEOUT_S = 5.0
FIRST_SAMPLE_TIMEOUT_S = 10.0  # the longest wait for nvidia-smi's first sample


def _queries(nvidia_smi: str, field: str) -> bool:
    done = subprocess.run([nvidia_smi, f"--query-gpu={field}", "--format=csv,noheader"], capture_output=True,
                          text=True, timeout=30)
    return done.returncode == 0


def supported_fields(nvidia_smi: str = "nvidia-smi", fields: tuple[str, ...] = GPU_FIELDS) -> list[str]:
    """The fields this driver answers. A field it does not know is replaced by its older name, or dropped with a
    warning."""
    kept = []
    for field in fields:
        if _queries(nvidia_smi, field):
            kept.append(field)
        elif field in FALLBACKS and _queries(nvidia_smi, FALLBACKS[field]):
            kept.append(FALLBACKS[field])
        else:
            print(f"gpusampler: nvidia-smi does not report {field}; it is not sampled", file=sys.stderr)
    return kept


def _utc_offset_s() -> float:
    local = time.localtime()
    return float(local.tm_gmtoff)


class GpuSampler:
    """A context manager: nvidia-smi loops run for the duration of the block. Entering returns only once the first
    board sample is written, so a run launched inside the block has a sample before its launch; a sampler that
    gives none within first_sample_timeout_s is stopped and raises RuntimeError."""

    def __init__(self, out_csv: Path, fields: list[str], interval_ms: int = 100, nvidia_smi: str = "nvidia-smi",
                 apps_csv: Path | None = None, apps_interval_ms: int = 1000,
                 first_sample_timeout_s: float = FIRST_SAMPLE_TIMEOUT_S) -> None:
        self.loops = [("--query-gpu", list(fields), interval_ms, out_csv)]
        if apps_csv is not None:
            self.loops.append(("--query-compute-apps", list(APP_FIELDS), apps_interval_ms, apps_csv))
        self.nvidia_smi = nvidia_smi
        self.first_sample_timeout_s = first_sample_timeout_s
        self.running: list[tuple[subprocess.Popen, threading.Thread]] = []

    def _start(self, flag: str, fields: list[str], interval_ms: int, out: Path) -> threading.Event:
        prefix = ["stdbuf", "-oL"] if shutil.which("stdbuf") else []
        cmd = [*prefix, self.nvidia_smi, f"{flag}={','.join(fields)}", "--format=csv,noheader,nounits",
               f"--loop-ms={interval_ms}"]
        sink = out.open("w")
        sink.write(f"# utc_offset_s={_utc_offset_s():.0f} interval_ms={interval_ms} command={' '.join(cmd)}\n")
        sink.write("host_time," + ",".join(fields) + "\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        first = threading.Event()

        def copy() -> None:
            assert proc.stdout is not None
            with sink:
                for line in proc.stdout:
                    sink.write(f"{time.time():.6f},{line.strip()}\n")
                    sink.flush()
                    first.set()

        reader = threading.Thread(target=copy, daemon=True)
        reader.start()
        self.running.append((proc, reader))
        return first

    def __enter__(self) -> GpuSampler:
        first = [self._start(flag, fields, interval_ms, out) for flag, fields, interval_ms, out in self.loops]
        if not first[0].wait(self.first_sample_timeout_s):  # the board loop; the apps loop is empty when idle
            self.__exit__(None, None, None)
            raise RuntimeError(f"{self.nvidia_smi} gave no sample within {self.first_sample_timeout_s:g} s")
        return self

    def __exit__(self, *exc: object) -> None:
        for proc, reader in self.running:
            proc.terminate()
            try:
                proc.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            reader.join()
            if proc.stdout is not None:
                proc.stdout.close()
        self.running = []


def _value(text: str) -> float | str | None:
    text = text.strip()
    if text in MISSING:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def read_samples(path: Path) -> list[dict]:
    """A sampler file as a list of dicts: host_time and each field, numbers as floats, missing readings as None."""
    lines = [line for line in path.read_text().splitlines() if line and not line.startswith("#")]
    if not lines:
        return []
    header = lines[0].split(",")
    rows = []
    for line in lines[1:]:
        values = line.split(",")
        if len(values) != len(header):
            continue  # a line cut off when the loop was stopped
        row = {name: _value(v) for name, v in zip(header, values)}
        row["host_time"] = float(values[0])
        rows.append(row)
    return rows


def _interpolate(points: list[tuple[float, float]], t: float) -> float:
    for (t1, w1), (t2, w2) in zip(points, points[1:]):
        if t1 <= t <= t2:
            return w1 if t2 == t1 else w1 + (w2 - w1) * (t - t1) / (t2 - t1)
    raise ValueError(f"{t} is outside the samples")


def energy_joules(samples: list[dict], start: float, end: float, field: str = "power.draw") -> dict:
    """Trapezoidal integral of power (W) over [start, end] in host time, with the edges interpolated. NaN unless
    samples exist at or before start and at or after end. max_gap_s is the longest interval between the samples
    used, so coarse coverage is visible."""
    points = sorted((s["host_time"], s[field]) for s in samples if s.get(field) is not None)
    before = [p for p in points if p[0] <= start]
    after = [p for p in points if p[0] >= end]
    if end <= start or not before or not after:
        return {"joules": math.nan, "max_gap_s": math.nan, "samples": 0}
    used = [p for p in points if before[-1][0] <= p[0] <= after[0][0]]
    path = [(start, _interpolate(used, start)), *[p for p in used if start < p[0] < end], (end, _interpolate(used, end))]
    joules = sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(path, path[1:]))
    gaps = [b[0] - a[0] for a, b in zip(used, used[1:])]
    return {"joules": joules, "max_gap_s": max(gaps) if gaps else 0.0, "samples": len(used)}
