"""Tests for analysis/runs.py: one run directory of either engine becomes one record of the plan's metrics.

Run from the repository root: python3 bench/cross-platform/tests/test_runs.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import runs  # noqa: E402

LAUNCH = 1000.0
BATCH = 65_536
BUDGET = 20 * BATCH  # 20 rollouts


def write_job(run_dir: Path, engine: str, kind: str, seed: int, wall_s: float = 30.0, returncode: int = 0,
              killed: str | None = None, footprint: int | None = 3 << 30, launch: float = LAUNCH) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    job = {"job_id": run_dir.name, "kind": kind, "engine": engine, "seed": seed, "config_args": [], "batch": BATCH,
           "checkpoints": kind != "track_a", "wall_limit_s": 3600.0, "policy": {}}
    record = {"launch_wall": launch, "exit_wall": launch + wall_s, "wall_s": wall_s, "returncode": returncode,
              "user_cpu_s": 12.0, "sys_cpu_s": 3.0, "max_rss_bytes": 1 << 26, "peak_footprint_bytes": footprint,
              "timed_out": killed == "wall limit", "killed_reason": killed}
    (run_dir / "job.json").write_text(json.dumps({"job": job, "record": record}))


def write_metal_log(run_dir: Path, iters: int = 20, dt: float = 0.5, nan_from: int | None = None) -> None:
    lines = []
    for i in range(1, iters + 1):
        loss = "nan" if nan_from is not None and i >= nan_from else "0.5"
        lines.append(f'{{"iter":{i},"steps":{i * BATCH},"elapsed_s":{i * dt:.4f},"sps":{BATCH / dt:.1f},'
                     f'"rollout_ms":100.0,"train_ms":{300.0 + i},"vf_loss":{loss},"ep_return":{0.25 * i}}}')
    (run_dir / "train.jsonl").write_text("\n".join(lines) + "\n")


def write_evals(run_dir: Path, scores: list[float | None], final: float | None = 40.0, every: int = 4) -> None:
    """Checkpoints every `every` rollouts; mtime 2 s after launch plus 0.5 s per rollout (startup of 2 s)."""
    cks = []
    for k, score in enumerate(scores, start=1):
        steps = k * every * BATCH
        curve = {"score_mean": score} if score is not None else {"error": "nonfinite_logits"}
        cks.append({"file": f"ck.{steps:012d}", "steps": steps, "mtime": LAUNCH + 2.0 + 0.5 * k * every,
                    "final": k == len(scores), "bytes": 10, "sha256": "0" * 64, "curve": curve})
    final_eval = None
    if cks:
        result = {"score_mean": final} if final is not None else {"error": "nonfinite_logits"}
        final_eval = {"file": cks[-1]["file"], "steps": cks[-1]["steps"], "result": result}
    (run_dir / "evals.json").write_text(json.dumps({"checkpoints": cks, "final_eval": final_eval}))


def write_native(run_dir: Path, native: float, reference: float, diverged: int, median_step: int | None,
                 envs: int = 1024) -> None:
    """native.json as runner/native_eval.py writes it, reduced to what the analysis reads."""
    def side(mean: float) -> dict:
        return {"episodes": envs, "score_mean": mean}
    (run_dir / "native.json").write_text(json.dumps({
        "report": {"result": {"reference": side(reference), "native": side(native)}},
        "divergence": {"envs": envs, "diverged": diverged, "median_step": median_step}}))


class MetalRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "defaults-s101"
        write_job(self.dir, "metalpuffer", "defaults", 101)
        write_metal_log(self.dir)
        write_evals(self.dir, [5.0, 25.0, 60.0, 55.0, 120.0])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def load(self) -> runs.Run:
        return runs.load_run(self.dir, budget_steps=BUDGET)

    def test_the_record_carries_the_outside_measurements(self) -> None:
        run = self.load()
        self.assertEqual((run.engine, run.kind, run.seed), ("metalpuffer", "defaults", 101))
        self.assertEqual(run.peak_memory_bytes, 3 << 30)  # the footprint where there is one
        self.assertAlmostEqual(run.cpu_use, 15.0 / 30.0)
        self.assertTrue(run.completed)

    def test_steady_state_rate_uses_log_points_from_ten_percent_of_the_budget(self) -> None:
        run = self.load()
        # points from iteration 2 (131,072 steps, 10% of 1,310,720) to 20: 18 iterations of 65,536 in 9 s
        self.assertAlmostEqual(run.steady_sps, 18 * BATCH / 9.0)
        self.assertAlmostEqual(run.end_to_end_sps, BUDGET / 30.0)
        self.assertAlmostEqual(run.training_s, 10.0)
        self.assertAlmostEqual(run.non_training_s, 20.0)

    def test_time_to_threshold_is_from_launch_to_the_first_checkpoint_that_reaches_it(self) -> None:
        run = self.load()
        t, event = run.time_to(50.0)
        self.assertEqual(event, 1)
        self.assertAlmostEqual(t, 2.0 + 0.5 * 12)  # the third checkpoint, at 12 rollouts
        self.assertEqual(run.steps_to(50.0), 12 * BATCH)

    def test_a_threshold_never_reached_is_censored_at_exit(self) -> None:
        t, event = self.load().time_to(200.0)
        self.assertEqual((t, event), (30.0, 0))
        self.assertIsNone(self.load().steps_to(200.0))

    def test_the_secondary_time_subtracts_the_startup_found_from_the_first_checkpoint(self) -> None:
        run = self.load()
        # checkpoint 1 (4 rollouts) was written 4.0 s after launch, when the log says 2.0 s of training had passed
        self.assertAlmostEqual(run.startup_s, 2.0)
        t, event = run.time_to(50.0, secondary=True)
        self.assertAlmostEqual(t, 6.0)

    def test_the_training_return_is_the_last_one_the_engine_logged(self) -> None:
        self.assertAlmostEqual(self.load().train_return_end, 0.25 * 20)  # MetalPuffer's ep_return

    def test_scores_and_the_final_score(self) -> None:
        run = self.load()
        self.assertEqual(run.final_score, 40.0)
        self.assertEqual([c.score for c in run.checkpoints], [5.0, 25.0, 60.0, 55.0, 120.0])

    def test_a_native_evaluation_is_read_with_its_divergence(self) -> None:
        write_native(self.dir, native=38.5, reference=40.0, diverged=1000, median_step=3)
        native = self.load().native
        self.assertEqual((native.score, native.reference_score), (38.5, 40.0))
        self.assertEqual((native.envs, native.diverged, native.median_step), (1024, 1000, 3))

    def test_a_run_without_a_native_evaluation_has_none(self) -> None:
        self.assertIsNone(self.load().native)

    def test_an_unscorable_native_evaluation_has_no_score(self) -> None:
        (self.dir / "native.json").write_text(json.dumps({"report": {"error": "nonfinite_logits"},
                                                          "divergence": None}))
        native = self.load().native
        self.assertEqual((native.score, native.reference_score, native.envs), (None, None, None))

    def test_a_checkpoint_without_a_score_never_reaches_a_threshold(self) -> None:
        write_evals(self.dir, [5.0, None, None], final=None)
        run = self.load()
        self.assertEqual(run.time_to(1.0), (2.0 + 0.5 * 4, 1))
        self.assertEqual(run.time_to(10.0)[1], 0)
        self.assertIsNone(run.final_score)

    def test_a_log_with_nan_is_read(self) -> None:
        write_metal_log(self.dir, nan_from=5)
        self.assertAlmostEqual(self.load().training_s, 10.0)


class KilledRunTest(unittest.TestCase):
    def test_a_killed_run_without_its_log_has_no_rates_and_is_not_completed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "tuned-s105"
            write_job(run_dir, "metalpuffer", "tuned", 105, wall_s=3600.0, returncode=-9, killed="wall limit")
            write_evals(run_dir, [5.0, 8.0])
            run = runs.load_run(run_dir, budget_steps=BUDGET)
        self.assertFalse(run.completed)
        self.assertIsNone(run.steady_sps)
        self.assertIsNone(run.end_to_end_sps)
        self.assertEqual(run.time_to(50.0), (3600.0, 0))


PUFFER_LOG = """# PufferLib log v1

[base]
seed = 101

[metrics]
agent_steps = 0,262144,524288,786432,1048576,1310720
uptime = 1.5,2,2.5,3,3.5,4
SPS = 0,524288,524288,524288,524288,524288
env/score = 0,1,2,3,4,5
"""


class PufferRunTest(unittest.TestCase):
    def test_pufferlib_s_binned_metrics_give_its_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "track_a-s101"
            write_job(run_dir, "pufferlib", "track_a", 101, wall_s=12.0, footprint=None)
            log = run_dir / "logs" / "breakout" / "track_a-s101.ini"
            log.parent.mkdir(parents=True)
            log.write_text(PUFFER_LOG)
            run = runs.load_run(run_dir, budget_steps=BUDGET)
        self.assertEqual(run.peak_memory_bytes, 1 << 26)  # no footprint on Linux: the resident set
        # from the first point at or after 131,072 steps (262,144 at 2 s) to the last (1,310,720 at 4 s)
        self.assertAlmostEqual(run.steady_sps, (1_310_720 - 262_144) / 2.0)
        self.assertAlmostEqual(run.training_s, 4.0)
        self.assertEqual(run.engine_metrics["env/score"][-1], 5.0)
        self.assertIsNone(run.final_score)  # no evaluations yet
        self.assertIsNone(run.train_return_end)  # this log has no env/episode_return

    def test_pufferlib_s_training_return_is_its_last_episode_return_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "track_a-s101"
            write_job(run_dir, "pufferlib", "track_a", 101, wall_s=12.0, footprint=None)
            log = run_dir / "logs" / "breakout" / "track_a-s101.ini"
            log.parent.mkdir(parents=True)
            log.write_text(PUFFER_LOG + "env/episode_return = 0,1.5,2.5,3.5,4.5,5.5\n")
            run = runs.load_run(run_dir, budget_steps=BUDGET)
        self.assertEqual(run.train_return_end, 5.5)


# A PufferLib run as short as the RTX 5090's (plan amendment 11). It launches at 1000.3 and exits 1.2 s later. Its clock
# runs 0.03 s per rollout and starts 0.5 s after launch, so 0.6 s of the run are outside the clock. Its log has two
# distinct points, at 18 and 20 rollouts. Checkpoints every 4 rollouts are written at 1000.92, 1001.04, 1001.16,
# 1001.28 and 1001.40, and a copy has truncated those times to whole seconds.
SHORT_LAUNCH = 1000.3
SHORT_WALL = 1.2
SHORT_OFFSET = 0.5
PER_ROLLOUT = 0.03
SHORT_SCORES = [5.0, 25.0, 60.0, 55.0, 120.0]


def write_short_puffer_run(run_dir: Path, scores: list[float] = SHORT_SCORES, truncate: bool = True,
                           seconds: list[float] | None = None) -> None:
    """The run above. `seconds` replaces the checkpoints' file times; without truncate they keep their fractions."""
    write_job(run_dir, "pufferlib", "defaults", 101, wall_s=SHORT_WALL, footprint=None, launch=SHORT_LAUNCH)
    log = run_dir / "logs" / "breakout" / f"{run_dir.name}.ini"
    log.parent.mkdir(parents=True, exist_ok=True)
    steps = [18 * BATCH] + [20 * BATCH] * 3
    uptime = [18 * PER_ROLLOUT] + [20 * PER_ROLLOUT] * 3
    log.write_text("[metrics]\nagent_steps = " + ",".join(map(str, steps)) + "\nuptime = "
                   + ",".join(f"{u:.4f}" for u in uptime) + "\n")
    cks = []
    for k, score in enumerate(scores, start=1):
        written = SHORT_LAUNCH + SHORT_OFFSET + 4 * k * PER_ROLLOUT
        mtime = seconds[k - 1] if seconds is not None else float(int(written)) if truncate else written
        cks.append({"file": f"{4 * k * BATCH:016d}.bin", "steps": 4 * k * BATCH, "mtime": mtime,
                    "final": k == len(scores), "bytes": 10, "sha256": "0" * 64, "curve": {"score_mean": score}})
    final_eval = {"file": cks[-1]["file"], "steps": cks[-1]["steps"], "result": {"score_mean": 40.0}}
    (run_dir / "evals.json").write_text(json.dumps({"checkpoints": cks, "final_eval": final_eval}))


class EngineClockTest(unittest.TestCase):
    """Plan amendment 11: the engine clock at a checkpoint, and the time to a threshold on it."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "defaults-s101"

    def test_a_checkpoint_before_the_first_log_point_is_timed_at_a_steady_rate_from_the_clock_s_zero(self) -> None:
        write_short_puffer_run(self.dir)
        run = runs.load_run(self.dir, budget_steps=BUDGET)
        # the log starts at 18 rollouts (0.54 s); 4 rollouts are 4/18 of the way there from zero steps at zero seconds
        self.assertAlmostEqual(run.engine_time_at(4 * BATCH), 4 * PER_ROLLOUT)
        self.assertAlmostEqual(run.engine_time_at(19 * BATCH), 19 * PER_ROLLOUT)  # between two log points, as before
        self.assertEqual(run.engine_time_at(0), 0.0)

    def test_a_log_that_has_a_point_at_zero_steps_keeps_it(self) -> None:
        write_job(self.dir, "pufferlib", "track_a", 101, wall_s=12.0, footprint=None)
        log = self.dir / "logs" / "breakout" / "defaults-s101.ini"
        log.parent.mkdir(parents=True)
        log.write_text(PUFFER_LOG)  # its first point is 0 steps at 1.5 s
        self.assertEqual(runs.load_run(self.dir, budget_steps=BUDGET).engine_time_at(0), 1.5)

    def test_the_engine_clock_time_to_a_threshold_is_the_clock_at_the_first_checkpoint_reaching_it(self) -> None:
        write_short_puffer_run(self.dir)
        t, event = runs.load_run(self.dir, budget_steps=BUDGET).engine_time_to(50.0)
        self.assertEqual(event, 1)
        self.assertAlmostEqual(t, 12 * PER_ROLLOUT)  # the third checkpoint, at 12 rollouts

    def test_metalpuffer_s_engine_clock_time_reads_its_own_log(self) -> None:
        write_job(self.dir, "metalpuffer", "defaults", 101)
        write_metal_log(self.dir)
        write_evals(self.dir, [5.0, 25.0, 60.0, 55.0, 120.0])
        t, event = runs.load_run(self.dir, budget_steps=BUDGET).engine_time_to(50.0)
        self.assertEqual((t, event), (6.0, 1))  # 12 rollouts at 0.5 s each; from launch it is 8 s, with 2 s of startup

    def test_a_threshold_never_reached_is_censored_at_the_engine_clock_s_last_point(self) -> None:
        write_short_puffer_run(self.dir)
        t, event = runs.load_run(self.dir, budget_steps=BUDGET).engine_time_to(200.0)
        self.assertEqual(event, 0)
        self.assertAlmostEqual(t, 20 * PER_ROLLOUT)

    def test_a_run_without_a_log_is_censored_at_zero_on_the_engine_clock(self) -> None:
        write_job(self.dir, "metalpuffer", "tuned", 105, wall_s=3600.0, returncode=-9, killed="wall limit")
        write_evals(self.dir, [5.0, 8.0])
        self.assertEqual(runs.load_run(self.dir, budget_steps=BUDGET).engine_time_to(50.0), (0.0, 0))


class LostTimesTest(unittest.TestCase):
    """Plan amendment 11: a run whose checkpoint file times kept only their whole second."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "defaults-s101"

    def lost(self, **kwargs: object) -> runs.Run:
        write_short_puffer_run(self.dir, **kwargs)
        return runs.load_run(self.dir, budget_steps=BUDGET, times_lost=True)

    def test_launch_to_threshold_is_two_bounds(self) -> None:
        run = self.lost()
        lower, event = run.time_to(50.0)
        upper, _ = run.time_to(50.0, bound=runs.UPPER)
        self.assertEqual(event, 1)
        self.assertAlmostEqual(lower, 12 * PER_ROLLOUT)  # the engine clock: it cannot start before launch
        self.assertAlmostEqual(upper, 12 * PER_ROLLOUT + 0.6)  # plus all of the run's time outside its clock
        self.assertLess(lower, SHORT_OFFSET + 12 * PER_ROLLOUT)  # the true time, 0.86 s, lies between them
        self.assertGreater(upper, SHORT_OFFSET + 12 * PER_ROLLOUT)

    def test_a_threshold_never_reached_is_censored_at_exit_under_both_bounds(self) -> None:
        run = self.lost()
        for bound in (runs.LOWER, runs.UPPER):
            t, event = run.time_to(200.0, bound=bound)
            self.assertEqual(event, 0)
            self.assertAlmostEqual(t, SHORT_WALL)

    def test_the_cold_start_is_not_measurable(self) -> None:
        run = self.lost()
        self.assertIsNone(run.startup_s)
        with self.assertRaises(ValueError):
            run.time_to(50.0, secondary=True)

    def test_measured_times_ignore_the_bound(self) -> None:
        write_short_puffer_run(self.dir, truncate=False)
        run = runs.load_run(self.dir, budget_steps=BUDGET)
        self.assertEqual(run.time_to(50.0), run.time_to(50.0, bound=runs.UPPER))
        self.assertAlmostEqual(run.time_to(50.0)[0], SHORT_OFFSET + 12 * PER_ROLLOUT)
        self.assertAlmostEqual(run.startup_s, SHORT_OFFSET)

    def test_the_whole_seconds_give_the_window_of_offsets_that_fit_every_checkpoint(self) -> None:
        run = self.lost()
        lo, hi = run.offset_window
        # the first checkpoint is in second 1000 and the second in 1001: the clock's zero is between 0.46 and 0.58 s
        # after launch, one checkpoint interval (0.12 s) apart, and the true offset is 0.5 s
        self.assertAlmostEqual(lo, 1001.0 - SHORT_LAUNCH - 8 * PER_ROLLOUT)
        self.assertAlmostEqual(hi, 1001.0 - SHORT_LAUNCH - 4 * PER_ROLLOUT)
        self.assertTrue(lo <= SHORT_OFFSET < hi)
        self.assertTrue(run.times_consistent)
        self.assertEqual(run.second_changes, (8 * BATCH,))  # the first checkpoint of second 1001

    def test_whole_seconds_that_no_single_offset_fits_are_inconsistent(self) -> None:
        run = self.lost(seconds=[1001.0, 1000.0, 1001.0, 1001.0, 1001.0])  # the second checkpoint before the first
        lo, hi = run.offset_window
        self.assertGreaterEqual(lo, hi)
        self.assertFalse(run.times_consistent)

    def test_a_window_outside_what_the_bounds_allow_is_inconsistent(self) -> None:
        run = self.lost(seconds=[1005.0] * 5)  # an offset of more than 4 s in a run of 1.2 s
        self.assertFalse(run.times_consistent)

    def test_a_run_with_measured_times_has_no_window(self) -> None:
        write_short_puffer_run(self.dir, truncate=False)
        run = runs.load_run(self.dir, budget_steps=BUDGET)
        self.assertIsNone(run.offset_window)
        self.assertTrue(run.times_consistent)


class LostSessionTest(unittest.TestCase):
    """Plan amendment 11: a session says in times_lost.json that a copy truncated its checkpoint times."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = Path(self.tmp.name)

    def declare(self) -> None:
        (self.session / runs.TIMES_LOST_FILE).write_text(json.dumps({"amendment": 11, "reason": "copied by rsync"}))

    def load(self) -> runs.Session:
        return runs.load_session(self.session, budget_for=lambda batch: BUDGET)

    def test_a_declared_session_loads_its_runs_as_lost(self) -> None:
        write_short_puffer_run(self.session / "defaults-s101")
        self.declare()
        self.assertEqual([r.times_lost for r in self.load().runs], [True])

    def test_an_undeclared_session_loads_measured_times(self) -> None:
        write_short_puffer_run(self.session / "defaults-s101", truncate=False)
        self.assertEqual([r.times_lost for r in self.load().runs], [False])

    def test_a_declared_session_whose_times_have_a_sub_second_part_is_refused(self) -> None:
        write_short_puffer_run(self.session / "defaults-s101", truncate=False)
        self.declare()
        with self.assertRaisesRegex(SystemExit, "sub-second"):
            self.load()

    def test_an_undeclared_checkpoint_timed_before_its_launch_is_refused_with_the_way_out(self) -> None:
        write_short_puffer_run(self.session / "defaults-s101")  # truncated: the first checkpoint is at 1000.0
        with self.assertRaisesRegex(SystemExit, "before its launch.*times_lost.json"):
            self.load()


class LoadSessionTest(unittest.TestCase):
    def test_interrupted_attempts_are_counted_and_not_loaded_as_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            for name in ("defaults-s101", "defaults-s102"):
                write_job(session / name, "metalpuffer", "defaults", int(name[-3:]))
                write_metal_log(session / name)
            (session / "defaults-s102.interrupted-1").mkdir()
            (session / "notes").mkdir()
            loaded = runs.load_session(session, budget_for=lambda batch: BUDGET)
        self.assertEqual(sorted(r.job_id for r in loaded.runs), ["defaults-s101", "defaults-s102"])
        self.assertEqual(loaded.interrupted, ["defaults-s102.interrupted-1"])


if __name__ == "__main__":
    unittest.main()
