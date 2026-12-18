"""Tests for analysis/comparisons.py: which runs feed which test, censoring, the RMST horizon, missing final scores,
Holm within each family, and "pending" whenever an engine has no data. The statistics themselves are tested in
test_stats.py.

Run from the repository root: python3 bench/cross-platform/tests/test_comparisons.py
"""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import comparisons, stats  # noqa: E402
from analysis.runs import Checkpoint, Native, Run  # noqa: E402

N_BOOT = 400  # small, so the tests stay fast; the report uses the plan's 20,000


def run(engine: str, kind: str, seed: int, *, sps: float = 1e6, wall: float = 50.0, crossing: float | None = None,
        final: float | None = 50.0, completed: bool = True, native: Native | None = None) -> Run:
    """A run whose single checkpoint scores 100 at `crossing` seconds after launch, or 0 when crossing is None."""
    budget = 1_000_000
    points = ((100_000, 0.1 * budget / sps), (budget, budget / sps))
    cks = (Checkpoint(budget, 1000.0 + (crossing if crossing is not None else wall - 1), True,
                      100.0 if crossing is not None else 0.0),)
    return Run(job_id=f"{kind}-s{seed}", engine=engine, kind=kind, seed=seed, batch=1, budget_steps=budget,
               launch_wall=1000.0, exit_wall=1000.0 + wall, wall_s=wall, returncode=0 if completed else -9,
               killed_reason=None if completed else "wall limit", user_cpu_s=1.0, sys_cpu_s=1.0, max_rss_bytes=1,
               peak_footprint_bytes=None, log_points=points, engine_metrics={}, checkpoints=cks, final_score=final,
               native=native)


def native(score: float | None, diverged: int = 1000, median_step: int = 3) -> Native:
    """A native evaluation over 1,024 envs."""
    return Native(score=score, reference_score=50.0, envs=1024, diverged=diverged, median_step=median_step)


class ThroughputTest(unittest.TestCase):
    def test_faster_runs_give_a_speedup_above_one_with_an_interval(self) -> None:
        fast = [run("pufferlib", "track_a", s, sps=2e6 + 1e4 * s) for s in range(10)]
        slow = [run("metalpuffer", "track_a", s, sps=1e6 + 1e4 * s) for s in range(10)]
        got = comparisons.compare_rates(fast, slow, "steady_sps", n_boot=N_BOOT)
        self.assertGreater(got["ratio_of_means"], 1.9)
        lo, hi = got["ratio_ci95"]
        self.assertLess(lo, got["ratio_of_means"])
        self.assertGreater(hi, got["ratio_of_means"])
        self.assertLess(got["welch"]["p"], 1e-6)
        self.assertEqual(got["n"], [10, 10])

    def test_runs_without_the_rate_are_counted_not_used(self) -> None:
        a = [run("pufferlib", "track_a", s, sps=2e6 + s) for s in range(5)]
        b = [run("metalpuffer", "track_a", s, sps=1e6 + s) for s in range(5)]
        b.append(run("metalpuffer", "track_a", 9, completed=False))
        got = comparisons.compare_rates(a, b, "end_to_end_sps", n_boot=N_BOOT)
        self.assertEqual(got["n"], [5, 5])
        self.assertEqual(got["missing"], [0, 1])


class ThresholdTest(unittest.TestCase):
    def test_success_rate_and_median_follow_the_crossings(self) -> None:
        arm = [run("metalpuffer", "defaults", s, crossing=10.0 + s) for s in range(6)]
        arm += [run("metalpuffer", "defaults", 10 + s, crossing=None, wall=60.0) for s in range(4)]
        got = comparisons.summarize_threshold(arm, 50.0)
        self.assertEqual((got["reached"], got["n"]), (6, 10))
        self.assertAlmostEqual(got["success_ci95"][0], stats.wilson_ci(6, 10)[0])
        self.assertEqual(got["km_median"]["median"], 14.0)  # S(t) falls to 0.5 at the fifth crossing, 14 s

    def test_rmst_horizon_is_the_shorter_of_the_two_longest_runs(self) -> None:
        a = [run("pufferlib", "defaults", s, crossing=5.0, wall=20.0) for s in range(5)]
        b = [run("metalpuffer", "defaults", s, crossing=30.0, wall=55.0) for s in range(5)]
        got = comparisons.compare_threshold(a, b, 50.0, n_boot=N_BOOT)
        self.assertEqual(got["rmst"]["tau"], 20.0)
        self.assertAlmostEqual(got["rmst"]["a"], 5.0)
        self.assertAlmostEqual(got["rmst"]["b"], 20.0)  # nobody in b reaches it before tau
        self.assertEqual(tuple(got["rmst"]["diff_ci95"]), (-15.0, -15.0))  # no spread in either arm
        self.assertLess(got["logrank"]["p"], 0.01)
        self.assertIn("fisher_p", got)

    def test_rmst_horizon_stops_where_a_curve_ends_above_zero(self) -> None:
        # a's longest run (30 s) crossed at 5 s; its last observation is a run censored at 12 s, where its
        # Kaplan-Meier curve is still 0.4. Past 12 s that curve is unknown, so tau stops there (amendment 3).
        a = [run("pufferlib", "defaults", s, crossing=5.0, wall=30.0) for s in range(3)]
        a += [run("pufferlib", "defaults", 10 + s, crossing=None, wall=12.0) for s in range(2)]
        b = [run("metalpuffer", "defaults", s, crossing=30.0, wall=55.0) for s in range(5)]
        got = comparisons.compare_threshold(a, b, 50.0, n_boot=N_BOOT)
        self.assertEqual((got["rmst"]["tau_plan"], got["rmst"]["tau"]), (30.0, 12.0))
        self.assertEqual(got["rmst"]["tau_limited_by"], ["a"])
        self.assertAlmostEqual(got["rmst"]["a"], 5.0 + 0.4 * 7.0)
        self.assertAlmostEqual(got["rmst"]["b"], 12.0)


class FinalScoreTest(unittest.TestCase):
    def test_runs_without_a_final_score_are_counted_and_scored_zero_in_the_sensitivity_analysis(self) -> None:
        a = [run("pufferlib", "defaults", s, final=100.0 + s) for s in range(8)]
        b = [run("metalpuffer", "defaults", s, final=90.0 + s) for s in range(6)]
        b += [run("metalpuffer", "defaults", 20 + s, final=None) for s in range(2)]
        got = comparisons.compare_final(a, b, margin=5.0)
        self.assertEqual(got["missing"], [0, 2])
        self.assertEqual(got["n"], [8, 6])
        self.assertEqual(got["sensitivity_zero"]["n"], [8, 8])
        self.assertEqual(got["b"]["mean"], 92.5)  # the six scored runs
        self.assertEqual(got["sensitivity_zero"]["b"]["mean"], 555 / 8)  # the same, with two zeros
        self.assertIn("tost", got)


class FamilyTest(unittest.TestCase):
    def test_holm_is_applied_within_a_family_only(self) -> None:
        tests = [{"family": "f1", "p": 0.01}, {"family": "f1", "p": 0.04}, {"family": "f2", "p": 0.03}]
        got = comparisons.with_holm(tests)
        self.assertEqual([t["p_holm"] for t in got], stats.holm([0.01, 0.04]) + [0.03])
        self.assertNotIn("p_holm", tests[0])  # the input is left as it was

    def test_a_family_whose_tests_all_lack_a_p_value_is_left_unadjusted(self) -> None:
        tests = [{"family": "pending", "p": None}, {"family": "pending", "p": None}, {"family": "f2", "p": 0.03}]
        self.assertEqual([t["p_holm"] for t in comparisons.with_holm(tests)], [None, None, 0.03])


class EngineSummaryTest(unittest.TestCase):
    def test_each_arm_is_described_on_its_own(self) -> None:
        runs = [run("metalpuffer", "track_a", s, sps=1e6 + s) for s in range(4)]
        runs += [run("metalpuffer", "defaults", s, crossing=10.0 + s, final=40.0 + s) for s in range(3)]
        runs.append(run("metalpuffer", "defaults", 9, final=None, completed=False))
        got = comparisons.describe_engine(runs, n_boot=N_BOOT)
        self.assertEqual(sorted(got), ["defaults", "track_a"])
        self.assertEqual((got["defaults"]["n"], got["defaults"]["completed"]), (4, 3))
        self.assertEqual(got["defaults"]["final_score"]["missing"], 1)
        self.assertEqual(got["defaults"]["rates"]["end_to_end_sps"]["missing"], 1)
        self.assertAlmostEqual(got["track_a"]["rates"]["steady_sps"]["describe"]["mean"], 1e6 + 1.5)
        self.assertEqual(got["track_a"]["rates"]["steady_sps"]["mean_ci95"],
                         stats.mean_ci_t([1e6 + s for s in range(4)]))  # section 9: t intervals for means
        self.assertEqual(got["defaults"]["final_score"]["mean_ci95"], stats.mean_ci_t([40.0, 41.0, 42.0]))
        self.assertIn("median_ci95", got["defaults"]["final_score"])
        first = got["defaults"]["thresholds"][0]
        self.assertEqual((first["threshold"], first["reached"], first["n"]), (20.0, 3, 4))

    def test_each_primary_threshold_is_also_timed_from_the_engine_clock_zero(self) -> None:
        # Section 5's secondary time: the primary time less the run's startup, over the runs that have a startup.
        def with_startup(r: Run, startup: float) -> Run:
            first = Checkpoint(100_000, r.launch_wall + startup + r.engine_time_at(100_000), False, 0.0)
            return dataclasses.replace(r, checkpoints=(first, *r.checkpoints))

        runs = [with_startup(run("metalpuffer", "defaults", s, crossing=10.0 + s), 2.0) for s in range(3)]
        runs.append(dataclasses.replace(run("metalpuffer", "defaults", 9, crossing=12.0), log_points=()))
        got = comparisons.describe_engine(runs, n_boot=N_BOOT)["defaults"]["secondary_time"]
        self.assertEqual(got["missing"], 1)  # no engine log, so no startup to subtract
        self.assertEqual([t["threshold"] for t in got["thresholds"]], list(comparisons.PRIMARY_THRESHOLDS))
        first = got["thresholds"][0]
        self.assertEqual((first["time"], first["n"], first["reached"]), ("secondary", 3, 3))
        self.assertEqual(first["km_median"], stats.km_median([8.0, 9.0, 10.0], [1, 1, 1]))

    def test_an_arm_without_checkpoints_has_no_secondary_time(self) -> None:
        bare = dataclasses.replace(run("metalpuffer", "track_a", 1), checkpoints=())
        got = comparisons.describe_engine([bare], n_boot=N_BOOT)
        self.assertIsNone(got["track_a"]["secondary_time"])

    def test_each_arm_is_described_by_the_training_return_its_engine_logged_last(self) -> None:
        metal = [dataclasses.replace(run("metalpuffer", "track_a", s), engine_metrics={"ep_return": [0.5, 6.0 + s]})
                 for s in range(3)]
        bare = dataclasses.replace(run("metalpuffer", "track_a", 9), engine_metrics={})
        got = comparisons.describe_engine([*metal, bare], n_boot=N_BOOT)["track_a"]["train_return_end"]
        self.assertEqual((got["describe"]["n"], got["missing"]), (3, 1))
        self.assertAlmostEqual(got["describe"]["mean"], 7.0)
        puffer = [dataclasses.replace(run("pufferlib", "track_a", s),
                                      engine_metrics={"env/episode_return": [1.0, 40.0 + s]}) for s in range(3)]
        got = comparisons.describe_engine(puffer, n_boot=N_BOOT)["track_a"]["train_return_end"]
        self.assertAlmostEqual(got["describe"]["mean"], 41.0)


def both_engines(engine: str, speed: float, arms: tuple[str, ...] = ("defaults", "tuned")) -> list[Run]:
    runs = [run(engine, "track_a", s, sps=speed * (1e6 + 1e4 * s), wall=50.0 / speed) for s in range(5)]
    for arm in arms:
        runs += [run(engine, arm, s, crossing=(10.0 + s) / speed, wall=50.0 / speed, final=100.0 + s)
                 for s in range(5)]
    return runs


class CrossEngineTest(unittest.TestCase):
    def test_every_planned_test_is_in_its_family(self) -> None:
        got = comparisons.cross_engine(both_engines("metalpuffer", 1.0), both_engines("pufferlib", 2.0),
                                       n_boot=N_BOOT)
        families = [t["family"] for t in got["tests"]]
        self.assertEqual([families.count(f) for f in ("throughput", "time_to_threshold", "final_score")], [2, 6, 2])
        self.assertAlmostEqual(got["throughput"]["steady_sps"]["ratio_of_means"], 0.5)  # MetalPuffer over PufferLib
        self.assertAlmostEqual(got["final_score"]["defaults"]["margin"], 0.05 * 102.0)
        self.assertEqual(len(got["secondary_ladder"]["pufferlib"]["tuned"]), 3)

    def test_an_arm_missing_on_one_side_is_pending_and_the_rest_is_compared(self) -> None:
        got = comparisons.cross_engine(both_engines("metalpuffer", 1.0), both_engines("pufferlib", 2.0, ("defaults",)),
                                       n_boot=N_BOOT)
        self.assertEqual(got["time_to_threshold"]["tuned"]["status"], "pending")
        self.assertEqual(got["final_score"]["tuned"]["status"], "pending")
        self.assertIn("p", got["throughput"]["steady_sps"]["welch"])
        self.assertIn("p", got["final_score"]["defaults"]["welch"])
        tuned = [t for t in got["tests"] if t["name"].startswith("tuned")]
        self.assertEqual(len(tuned), 4)
        self.assertTrue(all(t["p"] is None and t["p_holm"] is None for t in tuned))


class NativeTest(unittest.TestCase):
    """Amendment 5: native scores are described per arm and compared as a sensitivity analysis, outside Holm."""

    def test_an_arm_is_described_by_its_native_scores_and_their_difference_from_the_evaluator(self) -> None:
        arm = [run("metalpuffer", "tuned", s, final=50.0 + s, native=native(48.0 + s, diverged=1000 + s,
                                                                            median_step=3 + s))
               for s in range(5)]
        got = comparisons.describe_engine(arm, n_boot=N_BOOT)["tuned"]["native"]
        self.assertEqual(got["n"], 5)
        self.assertAlmostEqual(got["score"]["describe"]["mean"], 50.0)
        self.assertAlmostEqual(got["minus_evaluator"]["describe"]["mean"], -2.0)
        self.assertAlmostEqual(got["never_diverged_share"]["describe"]["mean"], 22 / 1024)
        self.assertEqual(got["median_divergence_step"]["describe"]["median"], 5)

    def test_an_arm_without_native_scores_has_none(self) -> None:
        arm = [run("metalpuffer", "tuned", s) for s in range(3)]
        self.assertIsNone(comparisons.describe_engine(arm, n_boot=N_BOOT)["tuned"]["native"])

    def test_an_unscorable_native_evaluation_is_counted_as_missing(self) -> None:
        arm = [run("metalpuffer", "tuned", s, native=native(48.0 + s)) for s in range(3)]
        arm.append(run("metalpuffer", "tuned", 9, native=Native(None, None, None, None, None)))
        got = comparisons.describe_engine(arm, n_boot=N_BOOT)["tuned"]["native"]
        self.assertEqual((got["n"], got["score"]["missing"], got["minus_evaluator"]["missing"]), (4, 1, 1))

    def both(self, cuda_native: bool = True) -> dict:
        metal = [run("metalpuffer", kind, s, native=native(48.0 + s)) for kind in ("track_a", "defaults", "tuned")
                 for s in range(5)]
        cuda = [run("pufferlib", kind, s, native=native(50.0 + s) if cuda_native else None)
                for kind in ("track_a", "defaults", "tuned") for s in range(5)]
        return comparisons.cross_engine(metal, cuda, n_boot=N_BOOT)

    def test_native_final_scores_are_compared_outside_the_holm_families(self) -> None:
        got = self.both()
        arms = got["native_final_score"]["arms"]
        self.assertEqual(sorted(arms), ["defaults", "tuned"])
        self.assertEqual(arms["tuned"]["n"], [5, 5])
        self.assertAlmostEqual(arms["tuned"]["margin"], 0.05 * 52.0)  # 5% of PufferLib defaults' native mean
        self.assertLess(arms["tuned"]["welch"]["p"], 0.2)
        self.assertIn("sensitivity", got["native_final_score"]["label"])
        self.assertEqual(len(got["tests"]), 10)
        self.assertFalse(any("native" in t["name"] for t in got["tests"]))

    def test_the_native_comparison_waits_for_native_scores_on_both_sides(self) -> None:
        arms = self.both(cuda_native=False)["native_final_score"]["arms"]
        self.assertEqual(arms["tuned"]["status"], "pending")
        self.assertIn("PufferLib", arms["tuned"]["reason"])


def lost(kind: str, seed: int, *, clock: float = 1.0, wall: float = 5.0, second: float | None = 2.0) -> Run:
    """A PufferLib run whose file times were lost (plan amendment 11). Its one checkpoint, at the budget, scores 100
    when `second` is given, and its file time is that whole second after launch. Its engine clock reads `clock`
    seconds there, so `wall - clock` seconds of the run are outside its clock."""
    r = run("pufferlib", kind, seed, sps=1_000_000 / clock, wall=wall, crossing=second)
    return dataclasses.replace(r, times_lost=True)


CLOCKS = [2.0, 4.0, 8.0]  # engine clocks at the budget that divide it exactly


class EngineClockTest(unittest.TestCase):
    """Plan amendment 11: time to a threshold on the engine's clock, for both engines."""

    def test_an_arm_is_summarized_on_the_engine_clock(self) -> None:
        # each run's only checkpoint is at the budget, which its clock reaches after budget / rate seconds
        arm = [run("metalpuffer", "defaults", s, sps=1e6 / clock, crossing=30.0) for s, clock in enumerate(CLOCKS)]
        got = comparisons.summarize_threshold(arm, 50.0, basis=comparisons.ENGINE)
        self.assertEqual((got["time"], got["reached"], got["n"]), ("engine", 3, 3))
        self.assertEqual(got["km_median"], stats.km_median(CLOCKS, [1, 1, 1]))

    def test_the_rmst_horizon_on_the_engine_clock_is_the_shorter_of_the_two_longest_clocks(self) -> None:
        a = [run("metalpuffer", "defaults", s, sps=1e6 / 8.0, crossing=30.0, wall=55.0) for s in range(5)]
        b = [run("pufferlib", "defaults", s, sps=1e6 / 2.0, crossing=5.0, wall=20.0) for s in range(5)]
        got = comparisons.compare_threshold(a, b, 50.0, n_boot=N_BOOT, basis=comparisons.ENGINE)
        self.assertEqual(got["rmst"]["tau"], 2.0)  # b's clock ends at 2 s; from launch to exit it would be 20 s
        self.assertAlmostEqual(got["rmst"]["a"], 2.0)  # nobody in a reaches it within 2 s of its clock
        self.assertAlmostEqual(got["rmst"]["b"], 2.0)
        self.assertEqual(got["a"]["time"], "engine")

    def test_every_arm_with_checkpoints_is_described_on_the_engine_clock(self) -> None:
        arm = [run("metalpuffer", "defaults", s, sps=1e6 / clock, crossing=30.0) for s, clock in enumerate(CLOCKS)]
        arm.append(dataclasses.replace(run("metalpuffer", "defaults", 9, crossing=12.0), log_points=()))
        got = comparisons.describe_engine(arm, n_boot=N_BOOT)["defaults"]
        thresholds = got["engine_time"]["thresholds"]
        self.assertEqual(got["engine_time"]["missing"], 1)  # a checkpoint and no log: no clock to read it on
        self.assertEqual([t["threshold"] for t in thresholds],
                         list(comparisons.PRIMARY_THRESHOLDS + comparisons.SECONDARY_THRESHOLDS))
        self.assertEqual(thresholds[0]["km_median"], stats.km_median(CLOCKS, [1, 1, 1]))
        self.assertIsNone(got["reconstructed"])  # these times were measured

    def test_an_arm_without_checkpoints_has_no_engine_clock_time(self) -> None:
        bare = dataclasses.replace(run("metalpuffer", "track_a", 1), checkpoints=())
        self.assertIsNone(comparisons.describe_engine([bare], n_boot=N_BOOT)["track_a"]["engine_time"])


class LostTimesTest(unittest.TestCase):
    """Plan amendment 11: PufferLib's launch-to-threshold times are two bounds, and the comparison is run with each."""

    def cuda(self) -> list[Run]:
        """Each arm's clocks read 1 s at the threshold; the runs last 5 to 7 s, so their upper bounds are 5 to 7 s.
        (A checkpoint at the end of its run has its upper bound at the run's exit.)"""
        return [lost(kind, s, wall=5.0 + 0.5 * s) for kind in ("defaults", "tuned") for s in range(5)] + \
               [run("pufferlib", "track_a", s, sps=2e6) for s in range(5)]

    def metal(self, crossing: float) -> list[Run]:
        return [run("metalpuffer", kind, s, sps=1e6 / 8.0, crossing=crossing + 0.01 * s) for kind in ("defaults", "tuned")
                for s in range(5)] + [run("metalpuffer", "track_a", s, sps=1e6) for s in range(5)]

    def test_a_lost_arm_is_described_with_both_bounds_and_its_whole_second_check(self) -> None:
        arm = [lost("defaults", s) for s in range(4)] + [lost("defaults", 9, second=9.0)]
        got = comparisons.describe_engine(arm, n_boot=N_BOOT)["defaults"]
        self.assertEqual(got["thresholds"][0]["km_median"]["median"], 1.0)  # the lower bound: the engine clock
        rebuilt = got["reconstructed"]
        self.assertEqual(rebuilt["upper"][0]["km_median"]["median"], 5.0)  # plus the 4 s outside the clock
        self.assertEqual((rebuilt["upper"][0]["time"], rebuilt["runs"]), ("upper", 5))
        # file second 2 with the clock at 1 s puts the clock's zero 1 to 2 s after launch, within the 0 to 4 s allowed;
        # file second 9 would put it 8 s after launch, in a run of 5 s
        self.assertEqual(rebuilt["inconsistent"], ["defaults-s9"])
        self.assertEqual(rebuilt["per_run"][0]["window_s"], [1.0, 2.0])
        self.assertAlmostEqual(rebuilt["offset_upper_s"]["median"], 4.0)
        self.assertIsNone(got["secondary_time"]["thresholds"] or None)  # no cold start to subtract
        self.assertEqual(got["secondary_time"]["missing"], 5)

    def test_with_lost_times_the_family_s_tests_are_on_the_engine_clock(self) -> None:
        got = comparisons.cross_engine(self.metal(30.0), self.cuda(), n_boot=N_BOOT)
        self.assertEqual(got["time_basis"], "engine")
        first = got["time_to_threshold"]["defaults"][20.0]
        self.assertEqual((first["a"]["time"], first["b"]["time"]), ("engine", "engine"))
        self.assertEqual(first["a"]["km_median"]["median"], 8.0)  # MetalPuffer's clock, not its 30 s from launch
        families = [t["family"] for t in got["tests"]]
        self.assertEqual(families.count("time_to_threshold"), 6)
        self.assertEqual(got["secondary_ladder"]["pufferlib"]["tuned"][0]["time"], "engine")

    def test_launch_to_threshold_is_compared_with_each_bound_outside_the_families(self) -> None:
        got = comparisons.cross_engine(self.metal(30.0), self.cuda(), n_boot=N_BOOT)["launch_to_threshold"]
        lower, upper = got["lower"]["defaults"][20.0], got["upper"]["defaults"][20.0]
        self.assertEqual((lower["b"]["km_median"]["median"], upper["b"]["km_median"]["median"]), (1.0, 6.0))
        self.assertEqual(lower["a"]["km_median"], upper["a"]["km_median"])  # MetalPuffer's times are measured
        self.assertEqual(len(got["tests"]["lower"]), 6)
        self.assertTrue(all(t["p_holm"] is not None for t in got["tests"]["upper"]))
        self.assertIn("sensitivity", got["label"])
        self.assertEqual(got["check"], {"status": "same", "changed": []})  # 30 s against 1 s or 5 to 7 s

    def test_measured_times_keep_the_plan_s_launch_basis(self) -> None:
        got = comparisons.cross_engine(both_engines("metalpuffer", 1.0), both_engines("pufferlib", 2.0), n_boot=N_BOOT)
        self.assertEqual(got["time_basis"], "primary")
        self.assertNotIn("launch_to_threshold", got)
        self.assertEqual(got["time_to_threshold"]["defaults"][20.0]["a"]["time"], "primary")

    def test_a_conclusion_that_differs_between_the_bounds_is_named(self) -> None:
        # MetalPuffer gets there 3 s after launch: behind PufferLib's lower bound (1 s), ahead of its upper (5 to 7 s)
        got = comparisons.cross_engine(self.metal(3.0), self.cuda(), n_boot=N_BOOT)["launch_to_threshold"]["check"]
        self.assertEqual(got["status"], "changed")
        named = {(c["arm"], c["threshold"], c["conclusion"]) for c in got["changed"]}
        self.assertIn(("defaults", 20.0, "smaller_rmst"), named)
        self.assertIn(("tuned", 100.0, "smaller_km_median"), named)
        one = next(c for c in got["changed"] if (c["arm"], c["threshold"], c["conclusion"]) ==
                   ("defaults", 20.0, "smaller_rmst"))
        self.assertEqual((one["lower"], one["upper"]), ("pufferlib", "metalpuffer"))

    def test_a_threshold_first_reached_at_a_run_s_last_checkpoint_changes_the_rmst_conclusion(self) -> None:
        # The upper bound of a checkpoint written at the end of its run is the run's exit. When every PufferLib run
        # reaches the threshold only there, its upper-bound RMST is the horizon itself, as MetalPuffer's is: a tie.
        cuda = [lost(kind, s, wall=5.0) for kind in ("defaults", "tuned") for s in range(5)] + \
               [run("pufferlib", "track_a", s, sps=2e6) for s in range(5)]
        got = comparisons.cross_engine(self.metal(30.0), cuda, n_boot=N_BOOT)["launch_to_threshold"]["check"]
        one = next(c for c in got["changed"] if (c["arm"], c["threshold"], c["conclusion"]) ==
                   ("defaults", 20.0, "smaller_rmst"))
        self.assertEqual((one["lower"], one["upper"]), ("pufferlib", "tie"))

    def test_the_secondary_ladder_s_medians_are_part_of_the_check(self) -> None:
        got = comparisons.cross_engine(self.metal(3.0), self.cuda(), n_boot=N_BOOT)["launch_to_threshold"]["check"]
        # neither engine's checkpoints (score 100) reach 200, so there is no median to order under either bound
        self.assertFalse(any(c["threshold"] == 200.0 for c in got["changed"]))


class PendingTest(unittest.TestCase):
    def test_a_comparison_with_an_engine_that_has_no_runs_is_pending(self) -> None:
        metal = [run("metalpuffer", "track_a", s) for s in range(4)]
        got = comparisons.cross_engine(metal_runs=metal, cuda_runs=[], n_boot=N_BOOT)
        self.assertEqual(got["status"], "pending")
        self.assertIn("RTX 5090", got["reason"])


if __name__ == "__main__":
    unittest.main()
