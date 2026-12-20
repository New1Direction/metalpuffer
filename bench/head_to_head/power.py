"""Monotonic-clock resource sampling. System and board readings never share a ratio."""

from __future__ import annotations
import bisect
import math
import subprocess
import threading
import time

from common import BUILD


def ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class Sampler:
    def __init__(self, backend):
        self.backend = backend
        self.headers = ["monotonic_ns", "watts"]
        self.rows = []
        self.ready = threading.Event()
        self.proc = self.thread = None

    def _read(self):
        for line in self.proc.stdout:
            parts = [v.strip() for v in line.split(",")]
            try:
                if self.backend == "metal":
                    t, power, state = int(parts[0]), float(parts[1]), int(parts[2])
                    values = [state]
                else:
                    t, power = ns(), float(parts[0])
                    values = [
                        float(p) if p not in ("[N/A]", "N/A") else None
                        for p in parts[1:]
                    ]
                if math.isfinite(power) and power > 0:
                    self.rows.append((t, power, *values))
                    self.ready.set()
            except (ValueError, IndexError):
                continue

    def __enter__(self):
        if self.backend == "metal":
            args = [BUILD / "power"]
            self.headers.append("thermal_state")
        else:
            args = [
                "nvidia-smi",
                "-i",
                "0",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
                "--query-gpu=power.draw,temperature.gpu,clocks.sm,memory.used,power.limit,utilization.gpu",
            ]
            self.headers += [
                "temp_c",
                "sm_mhz",
                "used_mib",
                "limit_w",
                "utilization_pct",
            ]
        self.proc = subprocess.Popen(
            args, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        self.thread = threading.Thread(target=self._read)
        self.thread.start()
        self.ready.wait(2)
        return self

    def __exit__(self, *args):
        if self.rows and self.proc.poll() is None:
            time.sleep(0.18)  # bracket the last process exit with a measured sample
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.thread.join()
        self.proc.stdout.close()


def integrate(samples, windows):
    """Trapezoids with exact end interpolation and no unobserved extrapolation."""
    if not samples or not windows:
        return None
    stamps = [r[0] for r in samples]
    total_j = length = 0
    peak = 0
    for a, b in windows:
        if a < stamps[0] or b > stamps[-1] or b <= a:
            return None
        j = max(0, bisect.bisect_right(stamps, a) - 1)
        while j + 1 < len(samples) and stamps[j] < b:
            x0, y0 = samples[j][:2]
            x1, y1 = samples[j + 1][:2]
            if x1 - x0 > 500_000_000 or x1 <= x0:
                return None
            left, right = max(x0, a), min(x1, b)
            u = y0 + (left - x0) / (x1 - x0) * (y1 - y0)
            v = y0 + (right - x0) / (x1 - x0) * (y1 - y0)
            total_j += (u + v) / 2 * (right - left) * 1e-9
            length += (right - left) * 1e-9
            peak = max(peak, u, v)
            j += 1
    return {"seconds": length, "J": total_j, "avg_W": total_j / length, "peak_W": peak}


def metrics(rows, record):
    if not rows:
        return None
    launch, end = record["launch_ns"], record["exit_ns"]
    pairs = [(x["from_ns"], x["done_ns"]) for x in record["segments"]]
    active = integrate(rows, pairs)
    verified = next(
        (c for c in record["checkpoints"] if c.get("score", -1) >= 700), None
    )
    result = {
        "scope": "M4 PSTR"
        if record["job"]["backend"] == "metal"
        else "NVIDIA GPU board",
        "launch_to_exit": integrate(rows, [(launch, end)]),
        "active": active,
    }
    if active:
        result["J_per_M"] = active["J"] * 1e6 / record["segments"][-1]["steps"]
    if verified and "verified_ns" in verified:
        result["to_700"] = integrate(rows, [(launch, verified["verified_ns"])])
    return result
