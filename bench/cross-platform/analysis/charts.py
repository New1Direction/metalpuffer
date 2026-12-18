"""The report's charts, drawn from the same runs compare.py analyses. Each chart is an SVG file plus a CSV of exactly
what it plots, which is its table view.

    python3 bench/cross-platform/compare.py --metal <session> [--cuda <session>] --charts bench/cross-platform/charts

Every chart labels where its numbers come from: measured (the runs, the evaluator), calculated (means, intervals,
Kaplan-Meier estimates) or estimated (package energy on the Mac). A platform without runs is drawn as pending and
never filled in. Colour follows the engine in every chart: MetalPuffer blue, PufferLib orange.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import stats, svg  # noqa: E402
from analysis.comparisons import PRIMARY_THRESHOLDS  # noqa: E402
from analysis.runs import Checkpoint, Run  # noqa: E402
from runner import jobs  # noqa: E402

CHARTS = ("sps", "return_vs_time", "return_vs_steps", "time_to_target", "model_size", "energy", "speed_vs_quality")
WIDTH = 880
MARGIN = 24
PENDING = "pending: not measured yet"
TIME_GRID = 240  # points on the wall-clock axis of the learning curves
MINUTES_FROM_S = 300  # time axes switch from seconds to minutes past this
LAUNCH_CLOCK, ENGINE_CLOCK = "launch", "engine"  # what a time chart's seconds count (see clock_of)
CLOCK_AXIS = {LAUNCH_CLOCK: "since launch", ENGINE_CLOCK: "on the engine's clock"}
ENGINE_CLOCK_NOTE = ("Time: each engine's own clock at the checkpoint's step, which leaves start-up out (calculated; "
                     "BENCHMARK_PLAN.md amendment 11).")
STRIP_LEFT = 210  # where the strip plots' axis starts, right of the row names
NO_RUNS = "no runs in this arm"
Groups = dict[str, dict[str, list[Run]]]  # engine -> arm -> runs


@dataclass(frozen=True)
class Engine:
    key: str
    name: str
    css: str


ENGINES = (Engine("metalpuffer", "MetalPuffer · M4", "s1"), Engine("pufferlib", "PufferLib · RTX 5090", "s2"))
ARMS = (("track_a", "Track A: matched"), ("defaults", "Defaults"), ("tuned", "Tuned (Track B)"))
SHAPES = {"track_a": "triangle", "defaults": "circle", "tuned": "square"}
ENERGY = (("metalpuffer", "package_j_per_m_steps", "estimated: CPU + GPU + ANE package energy from powermetrics"),
          ("pufferlib", "board_j_per_m_steps", "calculated: GPU board energy from nvidia-smi"))


@dataclass(frozen=True)
class Chart:
    name: str
    svg: str
    header: tuple[str, ...]
    rows: tuple[tuple, ...]


@dataclass(frozen=True)
class CurvePoint:
    x: float
    n: int
    mean: float
    lo: float
    hi: float


@dataclass(frozen=True)
class ReachPoint:
    t: float
    share: float
    lo: float | None
    hi: float | None


def mean_interval(values: Sequence[float]) -> tuple[float, float, float]:
    """The mean and its 95% t interval; a single value, or identical values, give a zero-width interval."""
    mean = statistics.fmean(values)
    if len(values) < 2 or max(values) == min(values):
        return mean, mean, mean
    lo, hi = stats.mean_ci_t(list(values))
    return mean, lo, hi


def curve_by_steps(runs: Sequence[Run]) -> list[CurvePoint]:
    """Mean score over the runs at each checkpoint step. A checkpoint without a score (a diverged policy,
    amendment 1) is left out, so n can fall."""
    scores: dict[int, list[float]] = {}
    for r in runs:
        for c in r.checkpoints:
            if c.score is not None:
                scores.setdefault(c.steps, []).append(c.score)
    return [CurvePoint(steps, len(v), *mean_interval(v)) for steps, v in sorted(scores.items())]


def clock_of(groups: Groups) -> str:
    """The clock of the time charts: each engine's own when any run's checkpoint file times were lost
    (BENCHMARK_PLAN.md amendment 11), otherwise the time since launch."""
    lost = any(r.times_lost for by_arm in groups.values() for runs in by_arm.values() for r in runs)
    return ENGINE_CLOCK if lost else LAUNCH_CLOCK


def _on_clock(runs: Sequence[Run], clock: str) -> list[Run]:
    """The runs the clock can time: on the engine clock, those whose log times every checkpoint."""
    return [r for r in runs if clock == LAUNCH_CLOCK or r.has_engine_times]


def _written(run: Run, c: Checkpoint, clock: str) -> float:
    return run.engine_time_at(c.steps) if clock == ENGINE_CLOCK else c.mtime - run.launch_wall


def _ended(run: Run, clock: str) -> float:
    if clock == ENGINE_CLOCK:
        return run.training_s or 0.0
    last = run.checkpoints[-1].mtime if run.checkpoints else run.exit_wall
    return max(run.exit_wall, last) - run.launch_wall


def score_at(run: Run, t: float, clock: str = LAUNCH_CLOCK) -> float | None:
    """The score of the newest checkpoint written by t seconds on the clock (since launch unless it is the
    engine's): None before the first one, and None when that checkpoint has no score. After exit the run keeps its
    last policy."""
    newest = None
    for c in run.checkpoints:
        if _written(run, c, clock) > t:
            break
        newest = c
    return newest.score if newest else None


def curve_by_time(runs: Sequence[Run], points: int = TIME_GRID, clock: str = LAUNCH_CLOCK) -> list[CurvePoint]:
    """Mean score against seconds on the clock, from when every run has written a checkpoint until the last run
    ends."""
    scored = [r for r in _on_clock(runs, clock) if any(c.score is not None for c in r.checkpoints)]
    if not scored:
        return []
    start = max(_written(r, r.checkpoints[0], clock) for r in scored)
    end = max(_ended(r, clock) for r in scored)
    grid = [start + (end - start) * i / (points - 1) for i in range(points)] if end > start else [start]
    out = []
    for t in grid:
        values = [v for r in scored if (v := score_at(r, t, clock)) is not None]
        if values:
            out.append(CurvePoint(t, len(values), *mean_interval(values)))
    return out


def reach_curve(runs: Sequence[Run], threshold: float, clock: str = LAUNCH_CLOCK) -> list[ReachPoint]:
    """Share of runs that reached the threshold by each time: one minus the Kaplan-Meier estimate, with its
    pointwise 95% log(-log) band. Runs that never reach it are censored at exit (BENCHMARK_PLAN.md section 5), or on
    the engine clock where that clock ends (amendment 11)."""
    timed = _on_clock(runs, clock)
    data = [r.engine_time_to(threshold) if clock == ENGINE_CLOCK else r.time_to(threshold) for r in timed]
    rows = stats.kaplan_meier_band([t for t, _ in data], [e for _, e in data]) if timed else []
    return [ReachPoint(0.0, 0.0, None, None)] + [
        ReachPoint(t, 1.0 - s, None if hi is None else 1.0 - hi, None if lo is None else 1.0 - lo)
        for t, s, lo, hi in rows]


def time_unit(max_seconds: float) -> tuple[float, str]:
    return (60.0, "minutes") if max_seconds > MINUTES_FROM_S else (1.0, "seconds")


def has_runs(groups: Groups, engine: str) -> bool:
    return any(groups.get(engine, {}).values())


def engine_keys(groups: Groups, key: str) -> list[tuple[str, str, str]]:
    return [(e.name, e.css, key) if has_runs(groups, e.key) else (f"{e.name}: {PENDING}", e.css, "none")
            for e in ENGINES]


def _arms_with_runs(groups: Groups, need_checkpoints: bool = False) -> list[tuple[str, str]]:
    def present(arm: str) -> bool:
        # Track A disables periodic saves. PufferLib still writes one final policy, which supports a
        # final-score point but gives no trajectory. Keep single-checkpoint learning runs in Track C.
        minimum = (2 if arm == "track_a" else 1) if need_checkpoints else 0
        return any(len(r.checkpoints) >= minimum for e in ENGINES for r in groups.get(e.key, {}).get(arm, []))
    return [a for a in ARMS if present(a[0])] or [a for a in ARMS if a[0] != "track_a"]


def _caption(y: float, lines: Sequence[str]) -> list[str]:
    return [svg.text(MARGIN, y + 16 * i, line, "note") for i, line in enumerate(lines)]


def _strip(box: svg.Box, x: svg.Scale, values: Sequence[tuple[float, str]], css: str, unit: str) -> list[str]:
    """One row of a strip plot: a dot per run, the 95% t interval of the mean as a bar, the mean as a line and its
    value at the right."""
    mid = box.y + box.h / 2
    out = [svg.marker(x(v), mid + ((i % 5) - 2) * 3, f"dot faint {css}", tip=tip) for i, (v, tip) in enumerate(values)]
    mean, lo, hi = mean_interval([v for v, _ in values])
    lo, hi = max(lo, x.lo), min(hi, x.hi)  # the interval can pass the axis (a t interval below 0); draw what fits
    out.append(f'<rect x="{svg.num(x(lo))}" y="{svg.num(mid - 5)}" width="{svg.num(max(x(hi) - x(lo), 1))}" '
               f'height="10" rx="2" class="bar {css}"/>')
    out.append(svg.rule(x(mean), mid - 8, x(mean), mid + 8, "mean"))
    out.append(svg.text(box.right + 8, mid + 4, f"{svg.tick_label(round(mean, 2))} {unit}", "label"))
    return out


def sps_chart(groups: Groups) -> Chart:
    rows = tuple((e.key, arm, r.seed, r.job_id, r.steady_sps) for arm, _ in ARMS for e in ENGINES
                 for r in sorted(groups.get(e.key, {}).get(arm, []), key=lambda r: r.seed))
    values = [v / 1e6 for *_, v in rows if v is not None]
    ticks = svg.nice_ticks(0, max(values) * 1.05 if values else 1.0)
    row_h, header, gap, top = 28, 22, 12, 96
    plot = svg.Box(STRIP_LEFT, top, WIDTH - STRIP_LEFT - 110, len(ARMS) * (header + row_h * len(ENGINES) + gap) - gap)
    x = svg.Scale(ticks[0], ticks[-1], plot.x, plot.right)
    body = [*svg.legend(MARGIN, 74, engine_keys(groups, "circle")),
            *svg.x_axis(plot, x, ticks, "million agent steps per second, steady state", grid=True)]
    y = top
    for arm, arm_name in ARMS:
        body.append(svg.text(MARGIN, y + 15, arm_name, "label"))
        y += header
        for e in ENGINES:
            row = svg.Box(plot.x, y, plot.w, row_h)
            body.append(svg.text(MARGIN + 14, y + row_h / 2 + 4, e.name, "note"))
            arm_runs = groups.get(e.key, {}).get(arm, [])
            runs = [r for r in arm_runs if r.steady_sps is not None]
            if runs:
                body += _strip(row, x, [(r.steady_sps / 1e6, f"{e.name}, {arm_name}, seed {r.seed}: "
                                         f"{r.steady_sps / 1e6:.3f} M steps/s") for r in runs], e.css, "M/s")
            else:
                why = PENDING if not has_runs(groups, e.key) else NO_RUNS if not arm_runs else "no steady-state rate"
                body.append(svg.text(plot.x + 8, y + row_h / 2 + 4, why, "note"))
            y += row_h
        y += gap
    caption = ["Dots: runs (measured). Bar: 95% t interval of the mean; line and figure: the mean (calculated).",
               "Steady state: from the first log point at or after 10% of the budget to the last (BENCHMARK_PLAN.md "
               "section 8)."]
    height = plot.bottom + 50 + 16 * len(caption)
    doc = svg.document(WIDTH, height, "Training throughput", "Steady-state agent steps per second, per run",
                       "Strip plot of each run's steady-state training rate by arm and engine.",
                       [*body, *_caption(plot.bottom + 52, caption)])
    return Chart("sps", doc, ("engine", "arm", "seed", "job_id", "steady_sps"), rows)


def _panels(count: int, top: float, height: float, left_pad: float = 46) -> list[svg.Box]:
    gap = 28
    w = (WIDTH - 2 * MARGIN - left_pad * count - gap * (count - 1)) / count
    return [svg.Box(MARGIN + left_pad + i * (w + left_pad + gap), top, w, height) for i in range(count)]


def _curve_marks(points: Sequence[CurvePoint], x: svg.Scale, y: svg.Scale, css: str, scale_x: float) -> list[str]:
    upper = [(x(p.x / scale_x), y(p.hi)) for p in points]
    lower = [(x(p.x / scale_x), y(p.lo)) for p in points]
    return [svg.band(upper, lower, f"band {css}"),
            svg.polyline([(x(p.x / scale_x), y(p.mean)) for p in points], f"line {css}")]


def return_chart(groups: Groups, axis: str) -> Chart:
    """Mean evaluation score against agent steps (axis "steps") or seconds since launch (axis "time")."""
    arms = _arms_with_runs(groups, need_checkpoints=True)
    clock = clock_of(groups)
    curves = {(e.key, arm): (curve_by_steps(runs) if axis == "steps" else curve_by_time(runs, clock=clock))
              for e in ENGINES for arm, _ in arms if (runs := groups.get(e.key, {}).get(arm, []))}
    xs = [p.x for c in curves.values() for p in c] or [1.0]
    scale_x, unit = (1e6, "million agent steps") if axis == "steps" else time_unit(max(xs))
    unit = unit if axis == "steps" else f"{unit} {CLOCK_AXIS[clock]}"
    his = [p.hi for c in curves.values() for p in c] or [1.0]
    y_ticks = svg.nice_ticks(0, max(max(his), 1.0))
    panels = _panels(len(arms), 120, 240)
    body = [*svg.legend(MARGIN, 74, engine_keys(groups, "line"))]
    for (arm, arm_name), box in zip(arms, panels, strict=True):
        x_hi = max((p.x / scale_x for (_, a), c in curves.items() if a == arm for p in c), default=1.0)
        x_ticks = svg.nice_ticks(0, x_hi)
        x = svg.Scale(x_ticks[0], x_ticks[-1], box.x, box.right)
        y = svg.Scale(y_ticks[0], y_ticks[-1], box.bottom, box.y)
        body += [svg.text(box.x, box.y - 24, arm_name, "label"), *svg.y_axis(box, y, y_ticks, "score"),
                 *svg.x_axis(box, x, x_ticks, unit)]
        marks = [m for e in ENGINES if (e.key, arm) in curves
                 for m in _curve_marks(curves[(e.key, arm)], x, y, e.css, scale_x)]
        body += svg.clipped(box, f"{axis}-{arm}", marks)
    rows = tuple((engine, arm, p.x, p.n, p.mean, p.lo, p.hi) for (engine, arm), c in curves.items() for p in c)
    where = ("each checkpoint step" if axis == "steps" else
             "each time, holding each run's newest checkpoint, from when every run has one")
    caption = [f"Line: mean evaluation score over the runs at {where}; band: its 95% t interval (calculated).",
               "Scores: 256 episodes per checkpoint, eval seed 900001, the reference env on the CPU (measured). "
               "The CSV gives n at every point."]
    on_engine_clock = axis != "steps" and clock == ENGINE_CLOCK
    if on_engine_clock:
        caption.append(ENGINE_CLOCK_NOTE)
    title = "Evaluation return against " + ("environment steps" if axis == "steps" else
                                            "engine-clock time" if on_engine_clock else "wall-clock time")
    doc = svg.document(WIDTH, panels[0].bottom + 50 + 16 * len(caption), title,
                       "Mean score of the checkpoints, with 95% bands", f"Learning curves by arm, x axis: {unit}.",
                       [*body, *_caption(panels[0].bottom + 52, caption)])
    name = "return_vs_steps" if axis == "steps" else "return_vs_time"
    return Chart(name, doc, ("engine", "arm", "steps" if axis == "steps" else "seconds", "n", "mean", "lo", "hi"), rows)


def _reach_marks(points: Sequence[ReachPoint], end: float, x: svg.Scale, y: svg.Scale, css: str,
                 unit_s: float) -> list[str]:
    out, upper, lower = [], [], []
    for i, p in enumerate(points):
        nxt = points[i + 1].t if i + 1 < len(points) else end
        if p.lo is None or p.hi is None:
            out.append(svg.band(upper, lower, f"band {css}"))
            upper, lower = [], []
            continue
        upper += [(x(p.t / unit_s), y(p.hi)), (x(nxt / unit_s), y(p.hi))]
        lower += [(x(p.t / unit_s), y(p.lo)), (x(nxt / unit_s), y(p.lo))]
    out.append(svg.band(upper, lower, f"band {css}"))
    line = svg.steps_after([(x(p.t / unit_s), y(p.share)) for p in points] + [(x(end / unit_s), y(points[-1].share))])
    return [*out, svg.polyline(line, f"line {css}")]


def reach_chart(groups: Groups, thresholds: Sequence[float] = PRIMARY_THRESHOLDS) -> Chart:
    arms = _arms_with_runs(groups, need_checkpoints=True)
    clock = clock_of(groups)
    ends = {(e.key, arm): max((r.exit_wall - r.launch_wall if clock == LAUNCH_CLOCK else r.training_s or 0.0
                               for r in runs), default=0.0)
            for e in ENGINES for arm, _ in arms if (runs := groups.get(e.key, {}).get(arm, []))}
    unit_s, unit = time_unit(max(ends.values(), default=1.0))
    x_ticks = svg.nice_ticks(0, max(max(ends.values(), default=1.0) / unit_s, 1e-9))
    y_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    body, rows, top, panel_h = [*svg.legend(MARGIN, 74, engine_keys(groups, "line"))], [], 120, 150
    for row, (arm, arm_name) in enumerate(arms):
        panels = _panels(len(thresholds), top + row * (panel_h + 92), panel_h)
        for threshold, box in zip(thresholds, panels, strict=True):
            x = svg.Scale(x_ticks[0], x_ticks[-1], box.x, box.right)
            y = svg.Scale(0.0, 1.0, box.bottom, box.y)
            body += [svg.text(box.x, box.y - 24, f"{arm_name}, score ≥ {threshold:g}", "label"),
                     *svg.y_axis(box, y, y_ticks, "share of runs", fmt=lambda v: f"{v:.0%}"),
                     *svg.x_axis(box, x, x_ticks, f"{unit} {CLOCK_AXIS[clock]}")]
            for e in ENGINES:
                runs = groups.get(e.key, {}).get(arm, [])
                if runs:
                    curve = reach_curve(runs, threshold, clock)
                    body += _reach_marks(curve, ends[(e.key, arm)], x, y, e.css, unit_s)
                    rows += [(e.key, arm, threshold, p.t, p.share, p.lo, p.hi) for p in curve]
    bottom = top + len(arms) * (panel_h + 92) - 92
    caption = ["Line: share of runs whose checkpoints had reached the score by that time: 1 minus the Kaplan-Meier "
               "estimate (calculated)."]
    caption += (["Band: pointwise 95% log(-log) Greenwood interval. Time: process launch to the checkpoint's file "
                 "time (measured); a run that never got there is censored at exit."] if clock == LAUNCH_CLOCK else
                ["Band: pointwise 95% log(-log) Greenwood interval. A run that never got there is censored where its "
                 "clock ends.", ENGINE_CLOCK_NOTE])
    doc = svg.document(WIDTH, bottom + 50 + 16 * len(caption), "Time to target return",
                       "Share of runs reaching each score threshold, by time "
                       + ("since launch" if clock == LAUNCH_CLOCK else "on the engine's clock"),
                       "Kaplan-Meier curves of time to each primary threshold, by arm and engine.",
                       [*body, *_caption(bottom + 52, caption)])
    return Chart("time_to_target", doc, ("engine", "arm", "threshold", "seconds", "share", "lo", "hi"), tuple(rows))


def speed_quality_chart(groups: Groups) -> Chart:
    points = [(e, arm, r) for e in ENGINES for arm, _ in ARMS for r in groups.get(e.key, {}).get(arm, [])]
    shown = [(e, arm, r) for e, arm, r in points if r.final_score is not None and r.steady_sps is not None]
    # Track A writes no checkpoints (plan, section 5), so the evaluator never scores it: not a failure.
    unevaluated = sum(arm == "track_a" and r.final_score is None for _, arm, r in points)
    skipped = len(points) - len(shown) - unevaluated
    x_ticks = svg.nice_ticks(0, max([r.steady_sps / 1e6 for *_, r in shown] or [1.0]) * 1.05)
    y_ticks = svg.nice_ticks(0, max([r.final_score for *_, r in shown] or [1.0]) * 1.05)
    box = svg.Box(MARGIN + 46, 140, WIDTH - 2 * MARGIN - 46 - 20, 340)
    x = svg.Scale(x_ticks[0], x_ticks[-1], box.x, box.right)
    y = svg.Scale(y_ticks[0], y_ticks[-1], box.bottom, box.y)
    arm_keys = [(name, "neutral", SHAPES[arm]) for arm, name in ARMS if any(a == arm for _, a, _ in shown)]
    body = [*svg.legend(MARGIN, 74, engine_keys(groups, "circle")), *svg.legend(MARGIN, 98, arm_keys),
            *svg.y_axis(box, y, y_ticks, "final score"),
            *svg.x_axis(box, x, x_ticks, "million agent steps per second, steady state")]
    names = dict(ARMS)
    body += [svg.marker(x(r.steady_sps / 1e6), y(r.final_score), f"dot {e.css}", SHAPES[arm],
                        f"{e.name}, {names[arm]}, seed {r.seed}: {r.steady_sps / 1e6:.3f} M steps/s, "
                        f"final score {r.final_score:.1f}") for e, arm, r in shown]
    caption = ["Each mark is one run: its steady-state rate (measured) against its final score, the mean of 1,024 "
               "episodes of its final checkpoint, eval seed 900002 (measured)."]
    if unevaluated:
        caption.append(f"{unevaluated} run{'s' if unevaluated != 1 else ''} write{'s' if unevaluated == 1 else ''} no "
                       f"checkpoints (Track A, by design), so {'it has' if unevaluated == 1 else 'they have'} no final "
                       f"score and {'is' if unevaluated == 1 else 'are'} not drawn.")
    if skipped:
        caption.append(f"{skipped} run{'s' if skipped != 1 else ''} without a final score "
                       f"{'is' if skipped == 1 else 'are'} not drawn: a crash, or a policy that diverged.")
    doc = svg.document(WIDTH, box.bottom + 50 + 16 * len(caption), "Speed against learning quality",
                       "Each run's training rate and final score", "Scatter of final score against training rate.",
                       [*body, *_caption(box.bottom + 52, caption)])
    rows = tuple((e.key, arm, r.seed, r.job_id, r.steady_sps, r.final_score) for e, arm, r in shown)
    return Chart("speed_vs_quality", doc, ("engine", "arm", "seed", "job_id", "steady_sps", "final_score"), rows)


def energy_chart(groups: Groups, per_run: dict[str, dict[str, dict]]) -> Chart | None:
    """Energy per million agent steps, each platform on its own axis with its own scope."""
    data = {engine: [(arm, r, v) for arm, _ in ARMS for r in groups.get(engine, {}).get(arm, [])
                     if (v := per_run.get(engine, {}).get(r.job_id, {}).get(key)) is not None]
            for engine, key, _ in ENERGY}
    if not any(data.values()):
        return None
    body, rows, top = [], [], 96
    for (engine, key, scope), e in zip(ENERGY, ENGINES, strict=True):
        values = data[engine]
        body.append(svg.text(MARGIN, top, f"{e.name}: {scope}", "label"))
        ticks = svg.nice_ticks(0, max([v for *_, v in values] or [1.0]) * 1.05)
        plot = svg.Box(STRIP_LEFT, top + 14, WIDTH - STRIP_LEFT - 110, 28 * len(ARMS))
        x = svg.Scale(ticks[0], ticks[-1], plot.x, plot.right)
        if values:
            body += svg.x_axis(plot, x, ticks, "joules per million agent steps", grid=True)
        for i, (arm, arm_name) in enumerate(ARMS):
            row = svg.Box(plot.x, plot.y + 28 * i, plot.w, 28)
            body.append(svg.text(MARGIN + 14, row.y + 18, arm_name, "note"))
            arm_values = [(v, f"{e.name}, {arm_name}, seed {r.seed}: {v:.1f} J per M steps")
                          for a, r, v in values if a == arm]
            if arm_values:
                body += _strip(row, x, arm_values, e.css, "J")
            else:
                why = (PENDING if not has_runs(groups, engine) else
                       NO_RUNS if not groups.get(engine, {}).get(arm) else "not captured")
                body.append(svg.text(plot.x + 8, row.y + 18, why, "note"))
        rows += [(engine, arm, r.seed, r.job_id, key, v) for arm, r, v in values]
        top = plot.bottom + (60 if values else 24)
    caption = ["Each platform is measured at its own scope, so the two are not comparable: no ratio between them is "
               "drawn or reported", "(BENCHMARK_PLAN.md section 8). Dots: runs; bar: 95% t interval of the mean; "
               "line and figure: the mean."]
    doc = svg.document(WIDTH, top + 16 * len(caption) + 10, "Energy per million agent steps",
                       "Within each platform only: the scopes differ and are not comparable across platforms",
                       "Energy per million agent steps per run, one panel per platform.",
                       [*body, *_caption(top + 8, caption)])
    return Chart("energy", doc, ("engine", "arm", "seed", "job_id", "measure", "j_per_m_steps"), tuple(rows))


def size_points(runs: Sequence[Run]) -> list[tuple[str, int, int, float | None]]:
    """(engine, hidden size, seed, steady SPS or None) for each run of the size sweep (amendment 4), sorted."""
    out = []
    for r in runs:
        hidden = jobs.hidden_size(r.config_args)
        if hidden is None:
            raise ValueError(f"{r.job_id}: its arguments set no hidden size")
        out.append((r.engine, hidden, r.seed, r.steady_sps))
    return sorted(out, key=lambda p: p[:3])


def model_size_chart(all_points: Sequence[tuple[str, int, int, float | None]]) -> Chart | None:
    """Steady-state rate against hidden size: points are (engine, hidden size, seed, steady SPS or None)."""
    if not all_points:
        return None
    points = [p for p in all_points if p[3] is not None]
    skipped = len(all_points) - len(points)
    sizes = sorted({h for _, h, _, _ in all_points})
    lo, hi = (sizes[0] / 1.4, sizes[-1] * 1.4)
    y_ticks = svg.nice_ticks(0, max([v for *_, v in points] or [1e6]) / 1e6 * 1.05)
    box = svg.Box(MARGIN + 46, 120, WIDTH - 2 * MARGIN - 46 - 20, 300)
    x = svg.Scale(lo, hi, box.x, box.right, log=True)
    y = svg.Scale(y_ticks[0], y_ticks[-1], box.bottom, box.y)
    present = {engine for engine, *_ in all_points}
    keys = [(e.name, e.css, "line") if e.key in present else (f"{e.name}: {PENDING}", e.css, "none") for e in ENGINES]
    body = [*svg.legend(MARGIN, 74, keys), *svg.y_axis(box, y, y_ticks, "million agent steps per second"),
            *svg.x_axis(box, x, sizes, "MinGRU hidden size (log scale), 4 layers, Track A otherwise")]
    for e in ENGINES:
        mine = [(h, s, v) for engine, h, s, v in points if engine == e.key]
        body += [svg.marker(x(h), y(v / 1e6), f"dot faint {e.css}", tip=f"{e.name}, hidden {h}, seed {s}: "
                            f"{v / 1e6:.3f} M steps/s") for h, s, v in mine]
        medians = [(h, statistics.median(v for hh, _, v in mine if hh == h)) for h in sorted({h for h, _, _ in mine})]
        body.append(svg.polyline([(x(h), y(m / 1e6)) for h, m in medians], f"line {e.css}"))
    caption = ["Dots: runs (measured); line: the median at each size (calculated). Exploratory: BENCHMARK_PLAN.md "
               "amendment 4."]
    if skipped:
        caption.append(f"{skipped} run{'s' if skipped != 1 else ''} without a steady-state rate "
                       f"{'is' if skipped == 1 else 'are'} not drawn: see the CSV.")
    doc = svg.document(WIDTH, box.bottom + 50 + 16 * len(caption), "Throughput against model size",
                       "Steady-state agent steps per second as the policy grows",
                       "Training rate against MinGRU hidden size.", [*body, *_caption(box.bottom + 52, caption)])
    return Chart("model_size", doc, ("engine", "hidden", "seed", "steady_sps"), tuple(all_points))


def write_csv(path: Path, chart: Chart) -> None:
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(chart.header)
        out.writerows(["" if v is None else v for v in row] for row in chart.rows)


def render(groups: Groups, per_run: dict[str, dict[str, dict]], out_dir: Path,
           sizes: Sequence[tuple[str, int, int, float]] = ()) -> list[Path]:
    """Every chart there is data for, as <name>.svg and <name>.csv in out_dir; returns the paths written."""
    built = [sps_chart(groups), return_chart(groups, "time"), return_chart(groups, "steps"), reach_chart(groups),
             model_size_chart(sizes), energy_chart(groups, per_run), speed_quality_chart(groups)]
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for chart in (c for c in built if c is not None):
        (out_dir / f"{chart.name}.svg").write_text(chart.svg)
        write_csv(out_dir / f"{chart.name}.csv", chart)
        written += [out_dir / f"{chart.name}.svg", out_dir / f"{chart.name}.csv"]
    return written
