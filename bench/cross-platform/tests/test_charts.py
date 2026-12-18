"""Tests for the report's charts (analysis/charts.py): what each chart computes from runs, and that every chart is
valid SVG with a CSV twin, draws a platform without runs as pending, and never invents a value.

Run from the repository root: python3 bench/cross-platform/tests/test_charts.py
"""

from __future__ import annotations

import csv
import dataclasses
import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import charts  # noqa: E402
from analysis.runs import Checkpoint, Run  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"
LAUNCH = 1_000.0


def make_run(job_id: str, ckpts: list[tuple[int, float, float | None]], kind: str = "defaults",
             engine: str = "metalpuffer", seed: int = 101, exit_after: float = 100.0, final: float | None = None,
             train_s: float = 10.0) -> Run:
    """A run with checkpoints given as (steps, seconds after launch, score)."""
    return Run(job_id=job_id, engine=engine, kind=kind, seed=seed, batch=131_072, budget_steps=10_000_000,
               launch_wall=LAUNCH, exit_wall=LAUNCH + exit_after, wall_s=exit_after, returncode=0, killed_reason=None,
               user_cpu_s=1.0, sys_cpu_s=1.0, max_rss_bytes=1, peak_footprint_bytes=None,
               log_points=((0, 0.0), (1_000_000, 1.0), (10_000_000, train_s)), engine_metrics={},
               checkpoints=tuple(Checkpoint(s, LAUNCH + t, False, sc) for s, t, sc in ckpts), final_score=final)


def texts(svg_text: str) -> list[str]:
    return [t.text or "" for t in ET.fromstring(svg_text).iter(f"{NS}text")]


class CurveTest(unittest.TestCase):
    def test_the_step_curve_averages_the_scored_runs_at_each_checkpoint(self) -> None:
        a = make_run("a", [(1_000_000, 10, 10.0), (2_000_000, 20, 20.0)])
        b = make_run("b", [(1_000_000, 12, 30.0), (2_000_000, 22, None)])  # diverged at 2M: no score
        first, second = charts.curve_by_steps([a, b])
        self.assertEqual((first.x, first.n, first.mean), (1_000_000, 2, 20.0))
        half_width = 12.706204736174705 * math.sqrt(200) / math.sqrt(2)  # t(0.975, 1) * SD / sqrt(n)
        self.assertAlmostEqual(first.hi - first.mean, half_width, places=6)
        self.assertAlmostEqual(first.mean - first.lo, half_width, places=6)
        self.assertEqual((second.x, second.n, second.mean, second.lo, second.hi), (2_000_000, 1, 20.0, 20.0, 20.0))

    def test_a_run_holds_its_newest_checkpoint_from_when_it_was_written(self) -> None:
        r = make_run("a", [(1_000_000, 10, 5.0), (2_000_000, 20, 8.0)], exit_after=25)
        self.assertEqual([charts.score_at(r, t) for t in (9.9, 10, 19.9, 20, 1_000)], [None, 5.0, 5.0, 8.0, 8.0])

    def test_the_time_curve_starts_when_every_run_has_a_policy(self) -> None:
        a = make_run("a", [(1_000_000, 10, 10.0), (2_000_000, 20, 20.0)], exit_after=30)
        b = make_run("b", [(1_000_000, 15, 30.0), (2_000_000, 40, 50.0)], exit_after=45)
        points = charts.curve_by_time([a, b], points=7)
        self.assertEqual(points[0].x, 15)
        self.assertEqual(points[-1].x, 45)
        self.assertTrue(all(p.n == 2 for p in points))
        at = {p.x: p.mean for p in points}
        self.assertEqual(at[15], 20.0)  # a: 10, b: 30
        self.assertEqual(at[25], 25.0)  # a: 20, b: 30
        self.assertEqual(at[45], 35.0)  # a: 20 (held after exit), b: 50

    def test_runs_without_any_score_are_left_out_of_the_time_curve(self) -> None:
        self.assertEqual(charts.curve_by_time([make_run("a", [(1_000_000, 10, None)])]), [])


class ReachTest(unittest.TestCase):
    def test_the_share_reaching_a_threshold_is_one_minus_kaplan_meier(self) -> None:
        group = [make_run(f"r{i}", [(1_000_000, t, 60.0 if reached else 10.0)], exit_after=t)
                 for i, (t, reached) in enumerate(((10, True), (20, True), (30, False), (40, True)))]
        curve = charts.reach_curve(group, 50.0)
        self.assertEqual([(p.t, p.share) for p in curve], [(0.0, 0.0), (10, 0.25), (20, 0.5), (40, 1.0)])
        self.assertTrue(curve[1].lo < 0.25 < curve[1].hi)
        self.assertEqual((curve[-1].lo, curve[-1].hi), (None, None))  # undefined where every run has reached it

    def test_time_units_switch_to_minutes_for_long_runs(self) -> None:
        self.assertEqual(charts.time_unit(299), (1.0, "seconds"))
        self.assertEqual(charts.time_unit(4_000), (60.0, "minutes"))


class EngineClockTest(unittest.TestCase):
    """Plan amendment 11: with lost file times, the time charts are on each engine's own clock. make_run's clock
    reads 1 s at 1M steps and train_s at 10M."""

    def test_a_run_holds_its_newest_checkpoint_from_the_engine_clock_at_its_step(self) -> None:
        r = make_run("a", [(1_000_000, 50, 5.0), (5_500_000, 60, 8.0)])  # written 50 and 60 s after launch
        got = [charts.score_at(r, t, charts.ENGINE_CLOCK) for t in (0.9, 1.0, 5.4, 5.5, 1_000)]
        self.assertEqual(got, [None, 5.0, 5.0, 8.0, 8.0])

    def test_the_time_curve_on_the_engine_clock_ends_at_the_longest_clock(self) -> None:
        a = make_run("a", [(1_000_000, 50, 10.0), (5_500_000, 60, 20.0)], train_s=10.0)
        b = make_run("b", [(1_000_000, 70, 30.0)], train_s=8.0)
        points = charts.curve_by_time([a, b], points=10, clock=charts.ENGINE_CLOCK)
        self.assertEqual((points[0].x, points[-1].x), (1.0, 10.0))
        self.assertEqual(points[0].mean, 20.0)  # a: 10, b: 30
        self.assertEqual(points[-1].mean, 25.0)  # a: 20, b: 30 (held after its clock ends)

    def test_the_share_reaching_a_threshold_is_timed_on_the_engine_clock(self) -> None:
        group = [make_run("early", [(1_000_000, 50, 60.0)]), make_run("late", [(5_500_000, 60, 60.0)]),
                 make_run("never", [(1_000_000, 50, 10.0)], train_s=8.0)]
        curve = charts.reach_curve(group, 50.0, charts.ENGINE_CLOCK)
        self.assertEqual([p.t for p in curve], [0.0, 1.0, 5.5])  # "never" is censored where its clock ends, 8 s
        self.assertAlmostEqual(curve[1].share, 1 / 3)

    def lost_groups(self) -> dict[str, dict[str, list[Run]]]:
        cuda = [dataclasses.replace(make_run(f"defaults-{s}", [(1_000_000, 0, 30.0), (5_500_000, 0, 60.0)],
                                             engine="pufferlib", seed=s, exit_after=3.0, train_s=2.0 + s % 2),
                                    times_lost=True) for s in range(101, 106)]
        return {"metalpuffer": metal_only()["metalpuffer"], "pufferlib": {"defaults": cuda}}

    def test_measured_times_keep_the_launch_clock(self) -> None:
        self.assertEqual(charts.clock_of(metal_only()), charts.LAUNCH_CLOCK)
        self.assertIn("seconds since launch", texts(charts.reach_chart(metal_only()).svg))

    def test_lost_file_times_put_the_time_charts_on_the_engine_clock(self) -> None:
        groups = self.lost_groups()
        self.assertEqual(charts.clock_of(groups), charts.ENGINE_CLOCK)
        reach, curve = charts.reach_chart(groups), charts.return_chart(groups, "time")
        for chart in (reach, curve):
            shown = texts(chart.svg)
            self.assertIn("seconds on the engine's clock", shown)
            self.assertNotIn("seconds since launch", shown)
            self.assertTrue(any("amendment 11" in t for t in shown), shown)
        seconds = [row[3] for row in reach.rows if row[0] == "pufferlib"]
        # PufferLib's clock at 5.5M steps: between 1 s at 1M steps and the 2 or 3 s it reads at 10M
        self.assertEqual(max(seconds), 1.0 + 4.5 / 9.0 * 2.0)
        metal = [row[3] for row in reach.rows if row[0] == "metalpuffer" and row[1] == "defaults"]
        self.assertLessEqual(max(metal), 12.0)  # its clock, which ends by 11 s; from launch it would be 20 s or more


def metal_only() -> dict[str, dict[str, list[Run]]]:
    group: dict[str, list[Run]] = {}
    for kind, base in (("track_a", 5.0), ("defaults", 60.0), ("tuned", 120.0)):
        group[kind] = [make_run(f"{kind}-{s}", [(1_000_000, 10 + s % 3, base / 2), (2_000_000, 20 + s % 3, base)],
                                kind=kind, seed=s, exit_after=30 + s % 3, final=base + s % 5, train_s=8 + s % 4)
                       for s in range(101, 106)]
    return {"metalpuffer": group, "pufferlib": {}}


class FigureTest(unittest.TestCase):
    def test_every_chart_is_valid_svg_with_a_csv_and_marks_the_missing_platform_pending(self) -> None:
        groups = metal_only()
        energy = {r.job_id: {"package_j_per_m_steps": 40.0 + r.seed % 3} for arm in groups["metalpuffer"].values()
                  for r in arm}
        with tempfile.TemporaryDirectory() as tmp:
            written = charts.render(groups, {"metalpuffer": energy, "pufferlib": {}}, Path(tmp))
            names = sorted(p.name for p in written)
            self.assertEqual(names, sorted(f"{n}.{ext}" for n in charts.CHARTS if n != "model_size"
                                           for ext in ("svg", "csv")))
            for path in written:
                if path.suffix == ".svg":
                    body = path.read_text()
                    self.assertNotIn("nan", body.lower())
                    self.assertTrue(any("pending" in t for t in texts(body)), path.name)

    def test_the_throughput_csv_has_one_row_per_run(self) -> None:
        chart = charts.sps_chart(metal_only())
        self.assertEqual(len(chart.rows), 15)
        self.assertEqual(chart.header[:4], ("engine", "arm", "seed", "job_id"))
        row = next(r for r in chart.rows if r[3] == "track_a-101")
        self.assertAlmostEqual(row[4], 9_000_000 / (8 + 101 % 4 - 1))

    def test_interval_bars_stay_on_the_axis_and_empty_arms_say_so(self) -> None:
        skewed = [make_run(f"d-{s}", [], seed=s, train_s=t) for s, t in ((101, 2.0), (102, 2.0), (103, 2.0),
                                                                          (104, 500.0))]
        chart = charts.sps_chart({"metalpuffer": {"defaults": skewed}, "pufferlib": {}})
        bars = [float(r.get("x")) for r in ET.fromstring(chart.svg).iter(f"{NS}rect")
                if "bar" in (r.get("class") or "")]
        self.assertEqual(len(bars), 1)
        self.assertGreaterEqual(bars[0], charts.STRIP_LEFT)  # the t interval's lower end is below 0 here
        words = texts(chart.svg)
        self.assertIn("no runs in this arm", words)  # Track A and tuned: MetalPuffer ran, but not these arms
        self.assertIn(charts.PENDING, words)  # PufferLib: nothing ran

    def test_final_only_track_a_is_a_score_but_not_a_learning_curve(self) -> None:
        groups = metal_only()
        groups["metalpuffer"]["track_a"] = [make_run("metal", [], kind="track_a")]
        cuda = make_run("cuda", [], kind="track_a", engine="pufferlib", final=780.0)
        groups["pufferlib"]["track_a"] = [
            dataclasses.replace(cuda, checkpoints=(Checkpoint(10_000_000, LAUNCH, True, 750.0),), times_lost=True)]
        for chart in (charts.return_chart(groups, "steps"), charts.return_chart(groups, "time"),
                      charts.reach_chart(groups)):
            self.assertEqual({row[1] for row in chart.rows}, {"defaults", "tuned"})
            self.assertNotIn("Track A: matched", " ".join(texts(chart.svg)))
        self.assertIn("Track A: matched", texts(charts.speed_quality_chart(groups).svg))

    def test_learning_curves_are_clipped_to_their_panels(self) -> None:
        chart = charts.return_chart(metal_only(), "steps")
        root = ET.fromstring(chart.svg)
        clipped = [g for g in root.iter(f"{NS}g") if g.get("clip-path")]
        self.assertEqual(len(clipped), 3)  # one per arm
        for g in clipped:
            self.assertTrue(any("band" in (p.get("class") or "") for p in g.iter(f"{NS}path")))
        ids = [c.get("id") for c in root.iter(f"{NS}clipPath")]
        self.assertEqual(len(ids), len(set(ids)))

    def test_speed_against_quality_skips_runs_without_a_final_score_and_says_so(self) -> None:
        groups = metal_only()
        runs = groups["metalpuffer"]["tuned"]
        groups["metalpuffer"]["tuned"] = [*runs[:-1], make_run("tuned-x", [], kind="tuned", final=None)]
        chart = charts.speed_quality_chart(groups)
        self.assertEqual(len(chart.rows), 14)
        self.assertTrue(any("1 run without a final score" in t for t in texts(chart.svg)))

    def test_speed_against_quality_does_not_call_runs_without_checkpoints_failures(self) -> None:
        # Track A writes no checkpoints by design, so it has no final score: that is neither a crash nor divergence.
        groups = metal_only()
        groups["metalpuffer"]["track_a"] = [make_run(f"track_a-{s}", [], kind="track_a", seed=s) for s in (101, 102)]
        chart = charts.speed_quality_chart(groups)
        words = texts(chart.svg)
        self.assertEqual(len(chart.rows), 10)  # the defaults and tuned runs
        self.assertFalse(any("crash" in t for t in words), words)
        self.assertTrue(any("2 runs write no checkpoints" in t for t in words), words)
        self.assertNotIn("Track A: matched", words)  # no Track A mark is drawn, so its key is left out

    def test_energy_keeps_each_platform_on_its_own_axis_and_scope(self) -> None:
        groups = metal_only()
        energy = {r.job_id: {"package_j_per_m_steps": 40.0} for arm in groups["metalpuffer"].values() for r in arm}
        chart = charts.energy_chart(groups, {"metalpuffer": energy, "pufferlib": {}})
        words = " ".join(texts(chart.svg))
        self.assertIn("estimated", words)
        self.assertIn("not comparable", words)
        self.assertIsNone(charts.energy_chart(groups, {"metalpuffer": {}, "pufferlib": {}}))

    def test_the_model_size_chart_needs_measured_points(self) -> None:
        self.assertIsNone(charts.model_size_chart([]))
        chart = charts.model_size_chart([("metalpuffer", 32, 101, 5.6e6), ("metalpuffer", 64, 101, 4.1e6)])
        self.assertEqual(len(chart.rows), 2)
        self.assertTrue(any("pending" in t for t in texts(chart.svg)))

    def test_size_points_come_from_each_runs_own_arguments(self) -> None:
        metal = dataclasses.replace(make_run("size-h0064-s301", [], kind="size", seed=301),
                                    config_args=("--hidden", "64"))
        cuda = dataclasses.replace(make_run("size-h0128-s302", [], kind="size", engine="pufferlib", seed=302),
                                   config_args=("--base.async=0", "--policy.hidden_size=128"))
        crashed = dataclasses.replace(metal, job_id="size-h0032-s303", seed=303, config_args=("--hidden", "32"),
                                      log_points=())
        points = charts.size_points([cuda, metal, crashed])
        self.assertEqual(points, [("metalpuffer", 32, 303, None), ("metalpuffer", 64, 301, metal.steady_sps),
                                  ("pufferlib", 128, 302, cuda.steady_sps)])
        chart = charts.model_size_chart(points)
        self.assertEqual(len(chart.rows), 3)
        self.assertTrue(any("1 run without a steady-state rate" in t for t in texts(chart.svg)))

    def test_csv_files_round_trip(self) -> None:
        chart = charts.sps_chart(metal_only())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            charts.write_csv(path, chart)
            with open(path, newline="") as f:
                rows = list(csv.reader(f))
        self.assertEqual(tuple(rows[0]), chart.header)
        self.assertEqual(len(rows), 16)


if __name__ == "__main__":
    unittest.main()
