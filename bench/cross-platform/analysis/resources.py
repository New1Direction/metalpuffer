"""What each run used: memory and CPU from the runner's record; on CUDA, board power, device memory, utilization,
temperature and clocks from the GPU sampler's gpu.csv (runner/gpusampler.py), over the run's own window, launch to
exit. Board energy is the scope nvidia-smi measures: the card alone, not the host. Metal energy comes from
powermetrics, run by the owner, and has a different scope (BENCHMARK_PLAN.md section 8), so no ratio between the
two is computed here.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import stats  # noqa: E402
from analysis.runs import Run  # noqa: E402
from runner import gpusampler, powermetrics  # noqa: E402

CUDA_KEYS = ("board_energy_j", "board_j_per_m_steps", "peak_device_mib", "mean_gpu_util", "max_temperature_c",
             "mean_sm_clock_mhz", "max_sample_gap_s")


def _in_window(samples: list[dict], run: Run, field: str) -> list[float]:
    return [s[field] for s in samples
            if run.launch_wall <= s["host_time"] <= run.exit_wall and isinstance(s.get(field), float)]


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def cuda_resources(run: Run, run_dir: Path) -> dict:
    """GPU numbers over one run's window; None where the sampler has nothing for it."""
    path = run_dir / "gpu.csv"
    if not path.exists():
        return {**dict.fromkeys(CUDA_KEYS), "note": "no gpu.csv"}
    samples = gpusampler.read_samples(path)
    energy = gpusampler.energy_joules(samples, run.launch_wall, run.exit_wall)
    joules = _finite(energy["joules"])
    steps = run.log_points[-1][0] if run.log_points else 0
    memory, util = _in_window(samples, run, "memory.used"), _in_window(samples, run, "utilization.gpu")
    temperature, clock = _in_window(samples, run, "temperature.gpu"), _in_window(samples, run, "clocks.sm")
    return {"board_energy_j": joules,
            "board_j_per_m_steps": joules / (steps / 1e6) if joules is not None and steps else None,
            "peak_device_mib": max(memory) if memory else None,
            "mean_gpu_util": statistics.fmean(util) if util else None,
            "max_temperature_c": max(temperature) if temperature else None,
            "mean_sm_clock_mhz": statistics.fmean(clock) if clock else None,
            "max_sample_gap_s": _finite(energy["max_gap_s"])}


def metal_resources(run: Run, power: list[powermetrics.Sample] | None = None) -> dict:
    """Peak physical footprint (amendment 1) and CPU use; with a powermetrics capture, package energy over the
    run's window (None when the capture does not cover it)."""
    out = {"peak_memory_bytes": run.peak_memory_bytes, "cpu_use": run.cpu_use}
    if power is None:
        return out
    joules = powermetrics.energy(power, run.launch_wall, run.exit_wall)["joules"]
    steps = run.log_points[-1][0] if run.log_points else 0
    return {**out, "package_energy_j": joules,
            "package_j_per_m_steps": joules / (steps / 1e6) if joules is not None and steps else None,
            "mean_package_w": joules / (run.exit_wall - run.launch_wall) if joules is not None else None}


def summarize(per_run: Sequence[dict]) -> dict:
    """Each numeric key described over the runs that have it; "missing" counts the runs where it is None or NaN.
    A key that every run lacks is kept, with n = 0, so the report shows it as missing."""
    keys = sorted({k for d in per_run for k, v in d.items()
                   if v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))})
    out = {}
    for key in keys:
        values, missing = stats.drop_missing([d.get(key) for d in per_run])
        out[key] = {**(stats.describe(values) if values else {"n": 0}), "missing": missing}
    return out
