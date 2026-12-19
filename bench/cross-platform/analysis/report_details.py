"""Additional descriptive tables for RESULTS.md, separate from compare.py's tests and decision rule.

Section 8 of the plan asks for energy to threshold. Integrate from launch to the first qualifying checkpoint,
conditional on reaching it. Keep both reconstructed endpoints (amendment 11) and require sample coverage for
each integral independently. Never compare board and package energy. Also retain the process memory measurements
(amendment 1) and the clock diagnostics behind the report. No host identifiers or raw paths are exported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare  # noqa: E402
from analysis import comparisons, resources, runs  # noqa: E402
from runner import gpusampler, powermetrics  # noqa: E402


def to_target(run: runs.Run, samples: list, threshold: float) -> dict:
    hit = run.first_reaching(threshold)
    result = {"reached": int(hit is not None)}
    if run.engine == "metalpuffer":
        result["package_j"] = (powermetrics.energy(samples, run.launch_wall, hit.mtime)["joules"]
                               if hit is not None else None)
        return result

    bounds = (runs.LOWER, runs.UPPER) if run.times_lost else (runs.LOWER,)
    for bound in bounds:
        key = f"board_{bound}_j" if run.times_lost else "board_j"
        joules = None
        if hit is not None:
            end = run.launch_wall + run.checkpoint_time(hit, bound)
            energy = gpusampler.energy_joules(samples, run.launch_wall, end)["joules"]
            if math.isfinite(energy):
                joules = energy
        result[key] = joules
    return result


def process_memory(run: runs.Run, apps: list[dict]) -> dict:
    """The board sampler includes other allocations. Use only an unambiguous compute process in this run."""
    inside = [s for s in apps if run.launch_wall <= s["host_time"] <= run.exit_wall]
    pids = {s["pid"] for s in inside}
    values = [s["used_memory"] for s in inside if isinstance(s.get("used_memory"), (int, float))]
    peak = max(values) if len(pids) == 1 and None not in pids and values else None
    host = run.max_rss_bytes / 2**20
    return {"host_mib": host, "process_device_mib": peak, "sum_mib": host + peak if peak is not None else None,
            "samples": len(values)}


def clock(run: runs.Run) -> dict:
    """Before/after is the rate to the first point divided by the rate from it to the last point."""
    steps, t = run.log_points[0]
    last, end = run.log_points[-1]
    ratio = (steps / t) / ((last - steps) / (end - t)) if t > 0 and end > t and last > steps else None
    return {"distinct_points": len(set(run.log_points)), "first_fraction": steps / run.budget_steps,
            "before_over_after": ratio, "checkpoints": len(run.checkpoints),
            "prelaunch": sum(c.mtime < run.launch_wall for c in run.checkpoints)}


def describe(session: Path, engine: str, power: list[powermetrics.Sample] | None = None) -> dict:
    metal = engine == "metalpuffer"
    rows = {}
    for r in compare._load(session).runs:
        if r.engine != engine or not r.completed or not r.log_points or not r.times_consistent:
            raise ValueError(f"{r.job_id}: expected a complete {engine} run with a consistent clock")
        rates = r.engine_metrics.get("sps" if metal else "SPS", [])
        vals = {"wall_s": r.wall_s, "cpu_cores": r.cpu_use, "steps": r.log_points[-1][0],
                "reported_sps_last": rates[-1] if rates else None, **clock(r)}
        samples = power or []
        if not metal:
            folder = session / r.job_id
            samples = gpusampler.read_samples(folder / "gpu.csv")
            apps = gpusampler.read_samples(folder / "gpu_apps.csv")
            vals.update(process_memory(r, apps))
            times = [s["host_time"] for s in samples if isinstance(s.get("power.draw"), (float, int))]
            vals["power_missed_launch"] = int(not times or min(times) > r.launch_wall)
            vals["power_missed_exit"] = int(not times or max(times) < r.exit_wall)
        if r.kind in comparisons.ARMS:
            for t in comparisons.PRIMARY_THRESHOLDS:
                vals.update({f"t{t:g}_{key}": value for key, value in to_target(r, samples, t).items()})
        rows.setdefault(r.kind, []).append(vals)
    return {kind: resources.summarize(group) for kind, group in sorted(rows.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", required=True, type=Path)
    parser.add_argument("--metal-power", required=True, type=Path)
    parser.add_argument("--cuda", required=True, type=Path, help="CUDA confirmatory directory")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    power, _ = powermetrics.read(args.metal_power)
    details = {"metalpuffer": describe(args.metal, "metalpuffer", power),
               "pufferlib": describe(args.cuda, "pufferlib")}
    args.out.write_text(json.dumps(compare.strict(details), indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
