"""Analyses the confirmatory runs of both engines, as BENCHMARK_PLAN.md section 9 and its amendments define, and
writes what RESULTS.md quotes. Needs no GPU and nothing outside the standard library.

    python3 bench/cross-platform/compare.py --metal runs/metal/<session> \\
        [--cuda runs/cuda/<session>/confirmatory] [--out results/confirmatory] [--n-boot 20000]

A side without a session is pending, and so is every comparison. The output is two files:
- <out>/analysis.json: every number, in strict JSON;
- <out>/summary.md: the tables, each row labelled measured, calculated, estimated or pending.
With --charts <dir>, the report's charts as well: an SVG and a CSV for each (analysis/charts.py).

Labels:
- measured: read from the runner, the engines' logs, the samplers or the evaluator, and summaries of those over runs;
- calculated: derived across runs or engines (ratios, differences, tests, Kaplan-Meier and RMST estimates, board
  energy);
- estimated: package energy on the Mac, which powermetrics estimates from Apple's energy model;
- pending: not run yet, or missing from every run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

XP = Path(__file__).resolve().parent
sys.path.insert(0, str(XP))

from analysis import charts, comparisons, resources, runs, timing  # noqa: E402
from runner import envinfo, jobs, powermetrics  # noqa: E402

NAMES = {"metalpuffer": "MetalPuffer (M4)", "pufferlib": "PufferLib (RTX 5090)"}
POWER_LABEL = ("estimated: CPU + GPU + ANE package power from Apple's energy model (powermetrics), which its "
               "manual says must not be compared across devices")
# Resource rows of summary.md: (key, what, format, label). Board power is measured by the card's sensors.
RESOURCE_ROWS = (("peak_memory_bytes", "peak memory (GiB)", lambda x: f"{x / 2**30:.2f}", "measured"),
                 ("cpu_use", "CPU use (cores)", lambda x: f"{x:.2f}", "measured"),
                 ("package_j_per_m_steps", "package energy per million agent steps (J)", lambda x: f"{x:.1f}",
                  "estimated"),
                 ("board_j_per_m_steps", "board energy per million agent steps (J)", lambda x: f"{x:.1f}",
                  "calculated"),
                 ("peak_device_mib", "peak device memory (MiB)", lambda x: f"{x:.0f}", "measured"),
                 ("mean_gpu_util", "GPU utilization (%)", lambda x: f"{x:.1f}", "measured"))
# Time-breakdown rows: (key, what, format, MetalPuffer's label, PufferLib's label). MetalPuffer logs its phase times
# per iteration; PufferLib's are its profiled shares applied to its steady rate (analysis/timing.py).
TIMING_ROWS = (("rollout_ms", "rollout time per rollout (ms)", lambda x: f"{x:.2f}", "measured", "calculated"),
               ("update_ms", "update time per rollout (ms)", lambda x: f"{x:.2f}", "measured", "calculated"),
               ("rollout_rate", "rollout rate (agent steps per second of rollout)", lambda x: f"{x / 1e6:.2f}M",
                "measured", "calculated"),
               ("physics_frames_per_s", "physics frames per second", lambda x: f"{x / 1e6:.2f}M", "calculated",
                "calculated"),
               ("replay_factor", "optimizer samples per agent step", lambda x: f"{x:.3f}", "calculated",
                "calculated"),
               ("optimizer_samples_per_s", "optimizer samples per second", lambda x: f"{x / 1e6:.2f}M",
                "calculated", "calculated"))
TIMING_DETAIL = ("source", "rollout_parts")  # per-run detail kept in analysis.json, not summarized
PENDING = {"status": "pending", "reason": "this platform has not run yet"}


def _tracks(session: Path) -> dict:
    """The configuration the session ran with: its own copy, else the repository's."""
    path = session / "tracks.json"
    tracks = json.loads((path if path.exists() else XP / "configs" / "tracks.json").read_text())
    if tracks["steady_state_from_fraction"] != runs.STEADY_FROM:
        raise SystemExit(f"{session}: steady_state_from_fraction is {tracks['steady_state_from_fraction']}, but "
                         f"analysis/runs.py uses {runs.STEADY_FROM}")
    return tracks


def _sustained(loaded: list[runs.Run]) -> dict | None:
    """The sustained block in launch order: whether the rate falls as the machine heats."""
    block = sorted((r for r in loaded if r.kind == "sustained"), key=lambda r: r.launch_wall)
    if not block:
        return None
    rates = [r.steady_sps for r in block]
    first, last = rates[0], rates[-1]
    return {"steady_sps_in_order": rates, "last_over_first": last / first if first and last else None}


def _load(session: Path) -> runs.Session:
    tracks = _tracks(session)
    return runs.load_session(session, budget_for=lambda batch: jobs.budget_steps(tracks, batch))


def describe_side(session: Path, engine: str, n_boot: int, seed: int,
                  power: list[powermetrics.Sample] | None = None) -> tuple[dict, list[runs.Run]]:
    loaded = _load(session)
    strays = sorted({r.engine for r in loaded.runs} - {engine})
    if strays:
        raise SystemExit(f"{session} holds {', '.join(strays)} runs, not only {engine} runs")
    per_run = {r.job_id: resources.cuda_resources(r, session / r.job_id) if engine == "pufferlib"
               else resources.metal_resources(r, power) for r in loaded.runs}
    per_run_timing = {r.job_id: timing.breakdown(r) for r in loaded.runs}
    kinds = sorted({r.kind for r in loaded.runs})
    side = {"status": "measured", "session": session.name, "interrupted": loaded.interrupted,
            "arms": comparisons.describe_engine(loaded.runs, n_boot, seed),
            "resources": {k: resources.summarize([per_run[r.job_id] for r in loaded.runs if r.kind == k])
                          for k in kinds},
            "timing": {k: resources.summarize([{key: v for key, v in per_run_timing[r.job_id].items()
                                                if key not in TIMING_DETAIL}
                                               for r in loaded.runs if r.kind == k]) for k in kinds},
            "sustained": _sustained(list(loaded.runs)), "per_run_resources": per_run,
            "per_run_timing": per_run_timing}
    return side, list(loaded.runs)


def analyse(metal: Path | None, cuda: Path | None, n_boot: int = comparisons.N_BOOT, seed: int = 0,
            metal_power: Path | None = None) -> dict:
    out: dict = {"n_boot": n_boot, "seed": seed}
    loaded: dict[str, list[runs.Run]] = {}
    samples, capture = None, None
    if metal_power is not None:
        samples, info = powermetrics.read(metal_power)
        capture = {"file": metal_power.name, "sha256": envinfo.sha256_file(metal_power), "label": POWER_LABEL, **info}
    for engine, session in (("metalpuffer", metal), ("pufferlib", cuda)):
        if session is None:
            out[engine], loaded[engine] = PENDING, []
        else:
            out[engine], loaded[engine] = describe_side(session, engine, n_boot, seed,
                                                        samples if engine == "metalpuffer" else None)
    if capture is not None and out["metalpuffer"] is not PENDING:
        out["metalpuffer"]["power_capture"] = capture
    out["comparison"] = comparisons.cross_engine(loaded["metalpuffer"], loaded["pufferlib"], n_boot, seed)
    return out


def draw_charts(metal: Path | None, cuda: Path | None, analysis: dict, out: Path, metal_sizes: Path | None = None,
                cuda_sizes: Path | None = None) -> list[Path]:
    """The report's charts, from the same sessions as the analysis and the per-run energy it found. The size
    sweeps (amendment 4) feed only the model-size chart."""
    groups: dict[str, dict[str, list[runs.Run]]] = {}
    for engine, session in (("metalpuffer", metal), ("pufferlib", cuda)):
        groups[engine] = {}
        for run in _load(session).runs if session is not None else ():
            groups[engine].setdefault(run.kind, []).append(run)
    per_run = {engine: analysis[engine].get("per_run_resources", {}) for engine in groups}
    sizes = [p for session in (metal_sizes, cuda_sizes) if session is not None
             for p in charts.size_points(_load(session).runs)]
    return charts.render(groups, per_run, out, sizes)


def strict(value: object) -> object:
    """value with NaN and infinities as None, tuples as lists and keys as strings, for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict(v) for v in value]
    return value


# Formatting for summary.md: each row is one number with its label.

def _rate(x: float) -> str:
    return f"{x / 1e6:.2f}M"


def _num(x: float) -> str:
    return f"{x:.4g}"


def _interval(ci: object, fmt: Callable[[float], str]) -> str:
    return f"[{fmt(ci[0])}, {fmt(ci[1])}]" if isinstance(ci, (list, tuple)) else "(interval undefined)"


def _p(test: object) -> str:
    return f"p = {test['p']:.3g}" if isinstance(test, dict) and "p" in test else "(test undefined)"


def _holm(analysis: dict, name: str) -> str:
    match = [t for t in analysis["comparison"].get("tests", []) if t["name"] == name]
    return f"Holm p = {match[0]['p_holm']:.3g}" if match and match[0]["p_holm"] is not None else "Holm p undefined"


def _described(label: str, summary: dict, fmt: Callable[[float], str], what: str) -> tuple[str, str, str] | None:
    d = summary["describe"]
    if d is None:
        return None
    mean_ci, median_ci = summary.get("mean_ci95"), summary.get("median_ci95")
    value = (f"mean {fmt(d['mean'])} {_interval(mean_ci, fmt) if mean_ci else ''}, median {fmt(d['median'])} "
             f"{_interval(median_ci, fmt) if median_ci else ''}, SD {fmt(d['sd']) if d['n'] > 1 else '-'}, "
             f"n = {d['n']}, {summary['missing']} {what}")
    return label, " ".join(value.split()), "measured"


def _summary_rows(prefix: str, summary: dict, specs: tuple | list) -> list[tuple[str, str, str]]:
    """One row per (key, what, format, label) in specs that the summary has: its median and IQR over the runs, or
    pending when every run lacks it."""
    rows = []
    for key, what, fmt, label in specs:
        d = summary.get(key)
        if d and d["n"]:
            rows.append((f"{prefix}: {what}", f"median {fmt(d['median'])}, IQR {fmt(d['q25'])} to "
                         f"{fmt(d['q75'])}, n = {d['n']}, {d['missing']} without it", label))
        elif d:
            rows.append((f"{prefix}: {what}", f"missing for all {d['missing']} runs", "pending"))
    return rows


def _engine_rows(analysis: dict, engine: str) -> list[tuple[str, str, str]]:
    side, name = analysis[engine], NAMES[engine]
    if side["status"] == "pending":
        return [(f"{name}: every measurement", "pending", "pending")]
    rows = []
    for kind, arm in side["arms"].items():
        rows += [row for metric, summary in arm["rates"].items()
                 if (row := _described(f"{name}, {kind}: {metric}", summary, _rate, "without it"))]
        if final := _described(f"{name}, {kind}: final score", arm["final_score"], _num, "without a score"):
            rows.append(final)
        for t in arm["thresholds"]:
            median = t["km_median"]["median"]
            rows.append((f"{name}, {kind}: reached {t['threshold']:g}, Kaplan-Meier median time",
                         f"{t['reached']}/{t['n']}, median {'not reached' if median is None else f'{median:.1f} s'}",
                         "calculated"))
    for kind, summary in side["resources"].items():
        rows += _summary_rows(f"{name}, {kind}", summary, RESOURCE_ROWS)
    labelled = [(key, what, fmt, metal if engine == "metalpuffer" else puffer)
                for key, what, fmt, metal, puffer in TIMING_ROWS]
    for kind, summary in side.get("timing", {}).items():
        rows += _summary_rows(f"{name}, {kind}", summary, labelled)
    sustained = side.get("sustained")
    if sustained and sustained["last_over_first"] is not None:
        rows.append((f"{name}: sustained block, last run's rate over the first's",
                     f"{sustained['last_over_first']:.3f}", "calculated"))
    return rows


def _comparison_rows(analysis: dict) -> list[tuple[str, str, str]]:
    comparison = analysis["comparison"]
    if comparison["status"] == "pending":
        return [("MetalPuffer against PufferLib: every comparison", "pending", "pending")]
    rows = []
    for metric, c in comparison["throughput"].items():
        if "ratio_of_means" in c:
            rows.append((f"Track A {metric}: MetalPuffer / PufferLib (BCa 95%)",
                         f"{c['ratio_of_means']:.3f} {_interval(c['ratio_ci95'], lambda x: f'{x:.3f}')}, "
                         f"Welch {_p(c['welch'])}, {_holm(analysis, f'track_a {metric} (Welch)')}", "calculated"))
        else:
            rows.append((f"Track A {metric}: MetalPuffer / PufferLib", "pending", "pending"))
    for arm, by_t in comparison["time_to_threshold"].items():
        if "status" in by_t:
            rows.append((f"{arm}: time to threshold", "pending", "pending"))
            continue
        for t, c in by_t.items():
            r = c["rmst"]
            rows.append((f"{arm} T={t:g}: RMST MetalPuffer - PufferLib up to {r['tau']:.1f} s",
                         f"{r['diff']:+.2f} s {_interval(r['diff_ci95'], lambda x: f'{x:+.2f}')}, log-rank "
                         f"{_p(c['logrank'])}, {_holm(analysis, f'{arm} T={t:g} (log-rank)')}", "calculated"))
    for arm, c in comparison["final_score"].items():
        if "welch" not in c:
            rows.append((f"{arm}: final score, MetalPuffer - PufferLib", "pending", "pending"))
            continue
        tost = c["tost"]
        rows.append((f"{arm}: final score, MetalPuffer - PufferLib (TOST margin +-{c['margin']:.3g})",
                     f"{c['a']['mean'] - c['b']['mean']:+.4g}, Welch {_p(c['welch'])}, "
                     f"{_holm(analysis, f'{arm} (Welch)')}, TOST {_p(tost)}", "calculated"))
    return rows


def summary_markdown(analysis: dict) -> str:
    lines = ["# Confirmatory results", "",
             "Generated by compare.py from analysis.json. Each row is one result with its label.", "",
             "| Metric | Value | Label |", "| --- | --- | --- |"]
    rows = [*_engine_rows(analysis, "metalpuffer"), *_engine_rows(analysis, "pufferlib"), *_comparison_rows(analysis)]
    lines += [f"| {metric} | {value} | {label} |" for metric, value, label in rows]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metal", type=Path, help="the Metal confirmatory session directory")
    parser.add_argument("--cuda", type=Path, help="the CUDA session's confirmatory directory")
    parser.add_argument("--metal-power", type=Path, help="the owner's powermetrics capture of the Metal session")
    parser.add_argument("--out", type=Path, default=XP / "results" / "confirmatory")
    parser.add_argument("--n-boot", type=int, default=comparisons.N_BOOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--charts", type=Path, help="also draw the report's charts into this directory")
    parser.add_argument("--metal-sizes", type=Path, help="the Metal size-sweep session (amendment 4), for --charts")
    parser.add_argument("--cuda-sizes", type=Path, help="the CUDA session's sizes directory, for --charts")
    args = parser.parse_args()
    analysis = analyse(args.metal, args.cuda, args.n_boot, args.seed, args.metal_power)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(strict(analysis), indent=1, allow_nan=False) + "\n")
    (args.out / "summary.md").write_text(summary_markdown(analysis))
    print(f"wrote {args.out / 'analysis.json'} and {args.out / 'summary.md'}")
    if args.charts is not None:
        written = draw_charts(args.metal, args.cuda, analysis, args.charts, args.metal_sizes, args.cuda_sizes)
        print(f"wrote {len(written) // 2} charts to {args.charts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
