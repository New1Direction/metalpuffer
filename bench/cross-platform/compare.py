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
from collections.abc import Callable, Sequence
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
                "calculated", "calculated"),
               ("startup_s", "cold start: launch to the engine's clock (s)", lambda x: f"{x:.2f}", "calculated",
                "calculated"),
               ("non_training_s", "time outside the engine's clock (s)", lambda x: f"{x:.2f}", "calculated",
                "calculated"))
TIMING_DETAIL = ("source", "rollout_parts")  # per-run detail kept in analysis.json, not summarized
# Amendment 5's rows for each Track C arm: (key of the arm's "native" summary, what, label).
NATIVE_ROWS = (("score", "native final score", "measured"),
               ("minus_evaluator", "native minus evaluator final score", "calculated"),
               ("never_diverged_share", "share of envs never diverged", "measured"),
               ("median_divergence_step", "median divergence step", "measured"))
SHORT_NAMES = {"metalpuffer": "MetalPuffer", "pufferlib": "PufferLib"}
FLAGGED_FILE = "flagged_runs.json"  # amendments 6 and 7: the session's runs flagged for activity on the machine
FLAGGED_LABEL = ("sensitivity analysis (amendments 6 and 7): the Metal throughput and time-to-threshold results without "
                 "the flagged runs, p values unadjusted; also the package energy, which the amendments do not name but "
                 "whose package power includes the activity")
PACKAGE_KEYS = ("package_energy_j", "package_j_per_m_steps", "mean_package_w")
Row = tuple[str, str, str]
PENDING = {"status": "pending", "reason": "this platform has not run yet"}
ENGINE_CLOCK_TIME = "time on the engine's clock at the checkpoint's step"  # from the log, not section 5's secondary
RULE_EXIT = 3  # amendment 11's decision rule: a conclusion differs between the two bounds of the reconstructed times
STARTUP_KEY = "startup_s"
LOST_STARTUP = ("not measurable: the checkpoint file times were lost (amendment 11); between 0 and the time outside "
                "the engine's clock")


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


def _by_kind(per_run: dict[str, dict], loaded: Sequence[runs.Run], keep: Callable[[str], bool]) -> dict:
    """For each kind of run, the summary over its runs of the per-run values whose keys keep accepts."""
    return {kind: resources.summarize([{k: v for k, v in per_run[r.job_id].items() if keep(k)}
                                       for r in loaded if r.kind == kind])
            for kind in sorted({r.kind for r in loaded})}


def describe_side(session: Path, engine: str, n_boot: int, seed: int,
                  power: list[powermetrics.Sample] | None = None) -> tuple[dict, list[runs.Run]]:
    loaded = _load(session)
    strays = sorted({r.engine for r in loaded.runs} - {engine})
    if strays:
        raise SystemExit(f"{session} holds {', '.join(strays)} runs, not only {engine} runs")
    per_run = {r.job_id: resources.cuda_resources(r, session / r.job_id) if engine == "pufferlib"
               else resources.metal_resources(r, power) for r in loaded.runs}
    per_run_timing = {r.job_id: timing.breakdown(r) for r in loaded.runs}
    side = {"status": "measured", "session": session.name, "interrupted": loaded.interrupted,
            "arms": comparisons.describe_engine(loaded.runs, n_boot, seed),
            "resources": _by_kind(per_run, loaded.runs, lambda k: True),
            "timing": _by_kind(per_run_timing, loaded.runs, lambda k: k not in TIMING_DETAIL),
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
    flagged = _flagged(metal, loaded["metalpuffer"]) if metal is not None else None
    if flagged is not None:
        without = _without(set(flagged["runs"]), out["metalpuffer"], loaded, n_boot, seed)
        out["metalpuffer"] = {**out["metalpuffer"], "flagged": {**flagged, "without": without}}
    return out


def _flagged(session: Path, loaded: Sequence[runs.Run]) -> dict | None:
    """The session's flagged runs (amendments 6 and 7), checked against the runs it holds; None when it flags
    none."""
    path = session / FLAGGED_FILE
    if not path.exists():
        return None
    doc = json.loads(path.read_text())
    flagged, overlap = list(doc["runs"]), list(doc.get("gpu_overlap", []))
    absent = sorted(set(flagged) - {r.job_id for r in loaded})
    if absent:
        raise SystemExit(f"{path} flags runs that {session.name} does not hold: {', '.join(absent)}")
    stray = sorted(set(overlap) - set(flagged))
    if stray:
        raise SystemExit(f"{path}: gpu_overlap names runs that are not flagged: {', '.join(stray)}")
    return {"rule": doc["rule"], "runs": flagged, "gpu_overlap": overlap}


def _without(flagged: set[str], side: dict, loaded: dict[str, list[runs.Run]], n_boot: int, seed: int) -> dict:
    """Amendment 6: the Metal throughput and time-to-threshold results again, without the flagged runs, and the
    package energy. The comparison keeps only those results; its p values are unadjusted."""
    kept = [r for r in loaded["metalpuffer"] if r.job_id not in flagged]
    comparison = comparisons.cross_engine(kept, loaded["pufferlib"], n_boot, seed)
    if comparison["status"] == "calculated":
        comparison = {k: comparison[k] for k in ("status", "a", "b", "throughput", "time_to_threshold")}
    arms = {kind: {k: arm[k] for k in ("n", "completed", "rates", "thresholds", "secondary_time", "engine_time")}
            for kind, arm in comparisons.describe_engine(kept, n_boot, seed).items()}
    return {"label": FLAGGED_LABEL, "n_kept": len(kept), "arms": arms,
            "timing": _by_kind(side["per_run_timing"], kept, lambda k: k not in TIMING_DETAIL),
            "resources": _by_kind(side["per_run_resources"], kept, lambda k: k in PACKAGE_KEYS),
            "comparison": comparison}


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


def _secs(x: float) -> str:
    """Seconds to three significant figures: PufferLib's times on the RTX 5090 are below 1 s."""
    return f"{x:.3g} s"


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


def _summary_rows(prefix: str, summary: dict, specs: tuple | list, suffix: str = "") -> list[Row]:
    """One row per (key, what, format, label) in specs that the summary has: its median and IQR over the runs, or
    pending when every run lacks it."""
    rows = []
    for key, what, fmt, label in specs:
        d = summary.get(key)
        if d and d["n"]:
            rows.append((f"{prefix}: {what}{suffix}", f"median {fmt(d['median'])}, IQR {fmt(d['q25'])} to "
                         f"{fmt(d['q75'])}, n = {d['n']}, {d['missing']} without it", label))
        elif d:
            rows.append((f"{prefix}: {what}{suffix}", f"missing for all {d['missing']} runs", "pending"))
    return rows


def _rate_rows(prefix: str, arm: dict, suffix: str = "") -> list[Row]:
    return [row for metric, summary in arm["rates"].items()
            if (row := _described(f"{prefix}: {metric}{suffix}", summary, _rate, "without it"))]


def _bounds_rows(prefix: str, arm: dict, note: str, suffix: str) -> list[Row]:
    """Amendment 11, for an arm whose file times were lost: each threshold's success count and the two bounds of its
    Kaplan-Meier median time from launch."""
    rows = []
    for lower, upper in zip(arm["thresholds"], arm["reconstructed"]["upper"], strict=True):
        lo, hi = lower["km_median"]["median"], upper["km_median"]["median"]
        median = "not reached" if lo is None or hi is None else f"between {_secs(lo)} and {_secs(hi)}"
        rows.append((f"{prefix}: reached {lower['threshold']:g}, Kaplan-Meier median time from launch, reconstructed "
                     f"(amendment 11){suffix}", f"{lower['reached']}/{lower['n']}, median {median}{note}", "calculated"))
    return rows


def _engine_clock_rows(prefix: str, arm: dict, note: str, suffix: str) -> list[Row]:
    """Amendment 11: each threshold's success count and Kaplan-Meier median time on the engine's clock."""
    timed = arm.get("engine_time") or {"thresholds": [], "missing": 0}
    without = f", {timed['missing']} without an engine clock" if timed["missing"] else ""
    rows = []
    for t in timed["thresholds"]:
        median = t["km_median"]["median"]
        rows.append((f"{prefix}: reached {t['threshold']:g}, Kaplan-Meier median {ENGINE_CLOCK_TIME}{suffix}",
                     f"{t['reached']}/{t['n']}, median {'not reached' if median is None else _secs(median)}"
                     f"{without}{note}", "calculated"))
    return rows


def _threshold_rows(prefix: str, arm: dict, note: str, suffix: str = "") -> list[Row]:
    """Each threshold's success count and Kaplan-Meier median from launch, then section 5's secondary time to each
    primary threshold, from the zero of the engine's clock, then the time on the engine's clock (amendment 11). An
    arm whose file times were lost has two bounds from launch instead of a median."""
    secondary = arm.get("secondary_time") or {"thresholds": [], "missing": 0}
    lost = arm.get("reconstructed") is not None
    rows = _bounds_rows(prefix, arm, note, suffix) if lost else []
    for t, since in [(t, "") for t in arm["thresholds"] if not lost] + [(t, " from the engine's clock")
                                                                        for t in secondary["thresholds"]]:
        median = t["km_median"]["median"]
        without = f", {secondary['missing']} without a startup time" if since and secondary["missing"] else ""
        rows.append((f"{prefix}: reached {t['threshold']:g}, Kaplan-Meier median time{since}{suffix}",
                     f"{t['reached']}/{t['n']}, median {'not reached' if median is None else f'{median:.1f} s'}"
                     f"{without}{note}", "calculated"))
    return rows + _engine_clock_rows(prefix, arm, note, suffix)


def _reconstruction_rows(prefix: str, rebuilt: dict) -> list[Row]:
    """Amendment 11's check of an arm's reconstruction against the whole seconds that survived: how many runs fit,
    how far apart the bounds are, and the offset windows by where in the run the file second first changes."""
    bad = rebuilt["inconsistent"]
    upper, width = rebuilt["offset_upper_s"], rebuilt["window_width_s"]
    rows = [(f"{prefix}: runs whose whole-second file times fit the reconstruction (amendment 11)",
             f"{rebuilt['runs'] - len(bad)}/{rebuilt['runs']}" + (f" (not {', '.join(bad)})" if bad else ""),
             "calculated"),
            (f"{prefix}: distance between the two bounds, the time outside the engine's clock (amendment 11)",
             f"median {_secs(upper['median'])}, min {_secs(upper['min'])}, max {_secs(upper['max'])}", "calculated"),
            (f"{prefix}: width of the offset window that the whole seconds allow (amendment 11)",
             f"median {_secs(width['median'])}, min {_secs(width['min'])}, max {_secs(width['max'])}, "
             f"{rebuilt['with_a_second_change']}/{rebuilt['runs']} runs with a change of second", "calculated")]
    for third in rebuilt["by_second_change"]:
        mid = third["window_mid_s"]
        rows.append((f"{prefix}: middle of the offset window, runs whose file second first changes in third "
                     f"{third['third_of_budget']} of the budget (amendment 11)",
                     f"median {_secs(mid['median'])}, min {_secs(mid['min'])}, max {_secs(mid['max'])}, "
                     f"n = {mid['n']}" if mid else "no runs", "calculated"))
    return rows


def _native_rows(prefix: str, native: dict | None) -> list[Row]:
    """Amendment 5's rows for one Track C arm, or a pending row while it has no native evaluation."""
    if native is None:
        return [(f"{prefix}: native final score", "pending", "pending")]
    rows = []
    for key, what, label in NATIVE_ROWS:
        row = _described(f"{prefix}: {what}", native[key], _num, "without it")
        rows.append((row[0], row[1], label) if row
                    else (f"{prefix}: {what}", f"missing for all {native[key]['missing']} runs", "pending"))
    return rows


def _native_marks(analysis: dict) -> dict[str, str]:
    """Amendment 5: for each engine with an arm whose native minus evaluator final score has a 95% interval that
    excludes 0, the note that goes beside every evaluator-based result of that engine."""
    marks = {}
    for engine, short in SHORT_NAMES.items():
        side = analysis[engine]
        if side["status"] == "pending":
            continue
        arms = []
        for kind, arm in side["arms"].items():
            ci = (arm.get("native") or {}).get("minus_evaluator", {}).get("mean_ci95")
            if isinstance(ci, (list, tuple)) and (ci[0] > 0 or ci[1] < 0):
                arms.append(kind)
        if arms:
            marks[engine] = (f"; amendment 5: {short} {' and '.join(arms)} native scores differ from the evaluator's "
                             f"(95% interval excludes 0)")
    return marks


def _timing_specs(engine: str) -> list[tuple]:
    return [(key, what, fmt, metal if engine == "metalpuffer" else puffer)
            for key, what, fmt, metal, puffer in TIMING_ROWS]


def _engine_rows(analysis: dict, engine: str, marks: dict[str, str]) -> list[Row]:
    side, name = analysis[engine], NAMES[engine]
    if side["status"] == "pending":
        return [(f"{name}: every measurement", "pending", "pending")]
    note = marks.get(engine, "")
    rows = []
    for kind, arm in side["arms"].items():
        rows += _rate_rows(f"{name}, {kind}", arm)
        if final := _described(f"{name}, {kind}: final score", arm["final_score"], _num, "without a score"):
            rows.append((final[0], final[1] + note, final[2]))
        if trained := _described(f"{name}, {kind}: training return at the end, from the engine's own log (not the "
                                 f"evaluator; descriptive)", arm["train_return_end"], _num, "without it"):
            rows.append(trained)
        rows += _threshold_rows(f"{name}, {kind}", arm, note)
        if arm.get("reconstructed") is not None:
            rows += _reconstruction_rows(f"{name}, {kind}", arm["reconstructed"])
        if kind in comparisons.ARMS:
            rows += _native_rows(f"{name}, {kind}", arm.get("native"))
    for kind, summary in side["resources"].items():
        rows += _summary_rows(f"{name}, {kind}", summary, RESOURCE_ROWS)
    for kind, summary in side.get("timing", {}).items():
        lost = side["arms"][kind].get("reconstructed") is not None
        specs = [spec for spec in _timing_specs(engine) if not (lost and spec[0] == STARTUP_KEY)]
        rows += _summary_rows(f"{name}, {kind}", summary, specs)
        if lost:
            what = next(spec[1] for spec in _timing_specs(engine) if spec[0] == STARTUP_KEY)
            rows.append((f"{name}, {kind}: {what}", LOST_STARTUP, "calculated"))
    sustained = side.get("sustained")
    if sustained and sustained["last_over_first"] is not None:
        rows.append((f"{name}: sustained block, last run's rate over the first's",
                     f"{sustained['last_over_first']:.3f}", "calculated"))
    return rows


PText = Callable[[str, dict], str]  # (the test's name in "tests", its result) -> how its p value is shown


def _throughput_rows(throughput: dict, p_text: PText, suffix: str = "") -> list[Row]:
    rows = []
    for metric, c in throughput.items():
        if "ratio_of_means" in c:
            rows.append((f"Track A {metric}: MetalPuffer / PufferLib (BCa 95%){suffix}",
                         f"{c['ratio_of_means']:.3f} {_interval(c['ratio_ci95'], lambda x: f'{x:.3f}')}, "
                         f"Welch {p_text(f'track_a {metric} (Welch)', c['welch'])}", "calculated"))
        else:
            rows.append((f"Track A {metric}: MetalPuffer / PufferLib{suffix}", "pending", "pending"))
    return rows


def _tau(x: float) -> str:
    return f"{x:.1f}" if x >= 10.0 else f"{x:.2f}"


def _clock_suffix(comparison: dict) -> str:
    """What follows a time-to-threshold comparison's name when it is on the engine's clock (amendment 11)."""
    return ", engine clock (amendment 11)" if comparison.get("time_basis") == comparisons.ENGINE else ""


def _unadjusted(name: str, test: dict) -> str:
    return f"{_p(test)} unadjusted"


def _launch_rows(launch: dict | None, note: str) -> list[Row]:
    """Amendment 11's sensitivity analysis: launch to threshold compared with each bound of PufferLib's
    reconstructed times, then the decision rule's result."""
    if launch is None:
        return []
    which = {"lower": "lower bound, which favours PufferLib", "upper": "upper bound"}
    rows = [row for bound, text in which.items()
            for row in _rmst_rows(launch[bound], _unadjusted, note,
                                  f", launch to threshold with PufferLib's times at their {text} (amendment 11)")]
    changes, checked = _changes(launch), sum(len(c) - 2 for c in launch["conclusions"]["lower"])
    return [*rows, ("Amendment 11's decision rule: conclusions that differ between the two bounds",
                    "; ".join(changes) if changes else f"none of the {checked} checked", "calculated")]


def _changes(launch: dict | None) -> list[str]:
    return [f"{c['arm']} T={c['threshold']:g}: {c['conclusion']} is {c['lower']} at the lower bound and {c['upper']} "
            "at the upper" for c in (launch or {"check": {"changed": []}})["check"]["changed"]]


def rule_changes(analysis: dict) -> list[str]:
    """Amendment 11's decision rule: one line for each conclusion of the comparison that differs between the two
    bounds of the reconstructed times. With any, the comparison is not to be reported."""
    return _changes(analysis["comparison"].get("launch_to_threshold"))


def _rmst_rows(time_to_threshold: dict, p_text: PText, note: str, suffix: str = "") -> list[Row]:
    rows = []
    for arm, by_t in time_to_threshold.items():
        if "status" in by_t:
            rows.append((f"{arm}: time to threshold{suffix}", "pending", "pending"))
            continue
        for t, c in by_t.items():
            r = c["rmst"]
            rows.append((f"{arm} T={t:g}: RMST MetalPuffer - PufferLib up to {_tau(r['tau'])} s{suffix}",
                         f"{r['diff']:+.2f} s {_interval(r['diff_ci95'], lambda x: f'{x:+.2f}')}, log-rank "
                         f"{p_text(f'{arm} T={t:g} (log-rank)', c['logrank'])}{note}", "calculated"))
    return rows


def _final_rows(analysis: dict, note: str) -> list[Row]:
    rows = []
    for arm, c in analysis["comparison"]["final_score"].items():
        if "welch" not in c:
            rows.append((f"{arm}: final score, MetalPuffer - PufferLib", "pending", "pending"))
            continue
        rows.append((f"{arm}: final score, MetalPuffer - PufferLib (TOST margin +-{c['margin']:.3g})",
                     f"{c['a']['mean'] - c['b']['mean']:+.4g}, Welch {_p(c['welch'])}, "
                     f"{_holm(analysis, f'{arm} (Welch)')}, TOST {_p(c['tost'])}{note}", "calculated"))
    return rows


def _native_comparison_rows(native: dict | None) -> list[Row]:
    """Amendment 5's sensitivity analysis: the final-score comparison on native scores, p values unadjusted."""
    rows = []
    for arm, c in (native or {}).get("arms", {}).items():
        if "welch" not in c:
            rows.append((f"{arm}: native final score, MetalPuffer - PufferLib", "pending", "pending"))
            continue
        rows.append((f"{arm}: native final score, MetalPuffer - PufferLib (sensitivity analysis, TOST margin "
                     f"+-{c['margin']:.3g})", f"{c['a']['mean'] - c['b']['mean']:+.4g}, Welch {_p(c['welch'])} "
                     f"unadjusted, TOST {_p(c['tost'])} unadjusted", "calculated"))
    return rows


def _comparison_rows(analysis: dict, marks: dict[str, str]) -> list[Row]:
    comparison = analysis["comparison"]
    if comparison["status"] == "pending":
        return [("MetalPuffer against PufferLib: every comparison", "pending", "pending")]
    note = "".join(marks.values())

    def holm(name: str, test: dict) -> str:
        return f"{_p(test)}, {_holm(analysis, name)}"

    return [*_throughput_rows(comparison["throughput"], holm),
            *_rmst_rows(comparison["time_to_threshold"], holm, note, _clock_suffix(comparison)),
            *_launch_rows(comparison.get("launch_to_threshold"), note), *_final_rows(analysis, note),
            *_native_comparison_rows(comparison.get("native_final_score"))]


def _flagged_rows(analysis: dict, marks: dict[str, str]) -> list[Row]:
    """Amendment 6's rows: the Metal results again without the flagged runs, when the session flags any."""
    side = analysis["metalpuffer"]
    flagged = side.get("flagged") if side["status"] != "pending" else None
    if flagged is None:
        return []
    without, name = flagged["without"], NAMES["metalpuffer"]
    suffix, note = f", without the {len(flagged['runs'])} flagged runs", marks.get("metalpuffer", "")
    rows = []
    for kind, arm in without["arms"].items():
        rows += _rate_rows(f"{name}, {kind}", arm, suffix) + _threshold_rows(f"{name}, {kind}", arm, note, suffix)
    for kind, summary in without["timing"].items():
        rows += _summary_rows(f"{name}, {kind}", summary, _timing_specs("metalpuffer"), suffix)
    package = [spec for spec in RESOURCE_ROWS if spec[0] in PACKAGE_KEYS]
    for kind, summary in without["resources"].items():
        rows += _summary_rows(f"{name}, {kind}", summary, package, f"{suffix} (not named in amendments 6 and 7)")
    comparison = without["comparison"]
    if comparison["status"] == "pending":
        return [*rows, (f"MetalPuffer against PufferLib{suffix}: every comparison", "pending", "pending")]

    return [*rows, *_throughput_rows(comparison["throughput"], _unadjusted, suffix),
            *_rmst_rows(comparison["time_to_threshold"], _unadjusted, "".join(marks.values()),
                        _clock_suffix(comparison) + suffix)]


def summary_markdown(analysis: dict) -> str:
    changes = rule_changes(analysis)
    stop = [f"**Not to be reported (BENCHMARK_PLAN.md amendment 11): {len(changes)} conclusions differ between the "
            "two bounds of PufferLib's reconstructed times. They are listed in the decision rule's row.**", ""]
    lines = ["# Confirmatory results", "", *(stop if changes else []),
             "Generated by compare.py from analysis.json. Each row is one result with its label.", "",
             "| Metric | Value | Label |", "| --- | --- | --- |"]
    marks = _native_marks(analysis)
    rows = [*_engine_rows(analysis, "metalpuffer", marks), *_engine_rows(analysis, "pufferlib", marks),
            *_comparison_rows(analysis, marks), *_flagged_rows(analysis, marks)]
    lines += [f"| {metric} | {value} | {label} |" for metric, value, label in rows]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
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
    args = parser.parse_args(argv)
    analysis = analyse(args.metal, args.cuda, args.n_boot, args.seed, args.metal_power)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(strict(analysis), indent=1, allow_nan=False) + "\n")
    (args.out / "summary.md").write_text(summary_markdown(analysis))
    print(f"wrote {args.out / 'analysis.json'} and {args.out / 'summary.md'}")
    changes = rule_changes(analysis)
    if changes:
        print("amendment 11's decision rule: the comparison is not to be reported, because these conclusions differ "
              "between the two bounds of the reconstructed times:\n  " + "\n  ".join(changes), file=sys.stderr)
        return RULE_EXIT
    if args.charts is not None:
        written = draw_charts(args.metal, args.cuda, analysis, args.charts, args.metal_sizes, args.cuda_sizes)
        print(f"wrote {len(written) // 2} charts to {args.charts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
