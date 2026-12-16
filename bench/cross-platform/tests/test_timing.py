"""Tests for analysis/timing.py: where each engine's training time goes, and its optimizer work per agent step.

Run from the repository root: python3 bench/cross-platform/tests/test_timing.py
"""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import timing  # noqa: E402
from analysis.runs import Checkpoint, Run  # noqa: E402

BATCH = 131_072
ITERS = 100
BUDGET = BATCH * ITERS


def make_run(engine: str, log_points: tuple, metrics: dict, config_args: tuple = (), resolved: dict | None = None,
             batch: int = BATCH) -> Run:
    return Run(job_id="r", engine=engine, kind="track_a", seed=101, batch=batch, budget_steps=BUDGET,
               launch_wall=1000.0, exit_wall=1100.0, wall_s=100.0, returncode=0, killed_reason=None, user_cpu_s=1.0,
               sys_cpu_s=1.0, max_rss_bytes=1, peak_footprint_bytes=None, log_points=log_points,
               engine_metrics=metrics, checkpoints=(), final_score=None, config_args=config_args,
               resolved=resolved or {})


def metal_run(config_args: tuple = ()) -> Run:
    """100 iterations: the first 5 compile shaders (300 ms rollouts), the rest take 30 + 1 + 10 + 1 ms."""
    slow = 5
    rollout = [300.0] * slow + [30.0] * (ITERS - slow)
    per_iter = [r + 12.0 for r in rollout]
    elapsed, t = [], 0.0
    for ms in per_iter:
        t += ms / 1000.0
        elapsed.append(t)
    steps = [BATCH * (i + 1) for i in range(ITERS)]
    metrics = {"steps": steps, "elapsed_s": elapsed, "rollout_ms": rollout, "gae_ms": [1.0] * ITERS,
               "train_ms": [10.0] * ITERS, "sync_ms": [1.0] * ITERS}
    return make_run("metalpuffer", tuple(zip(steps, elapsed)), metrics, config_args)


def puffer_bin(steps: float, uptime: float, rollout: float, train: float) -> dict:
    return {"agent_steps": steps, "uptime": uptime, "perf/rollout": rollout, "perf/eval_model": rollout * 0.5,
            "perf/eval_env": rollout * 0.4, "perf/eval_copy": rollout * 0.1, "perf/train": train}


def puffer_run(bins: list[dict], resolved: dict | None = None) -> Run:
    metrics = {k: [b[k] for b in bins] for k in bins[0]}
    points = tuple((int(b["agent_steps"]), b["uptime"]) for b in bins)
    return make_run("pufferlib", points, metrics, resolved=resolved)


class MetalBreakdownTest(unittest.TestCase):
    def test_per_rollout_times_come_from_the_steady_window_only(self) -> None:
        got = timing.breakdown(metal_run())
        self.assertEqual(got["source"], "measured")
        self.assertAlmostEqual(got["rollout_ms"], 30.0)  # the 300 ms compile iterations fall before 10%
        self.assertAlmostEqual(got["update_ms"], 12.0)  # GAE + training + synchronisation
        self.assertAlmostEqual(got["rollout_share"], 30.0 / 42.0)
        self.assertAlmostEqual(got["rollout_rate"], BATCH / 0.030)

    def test_rates_derived_from_the_steady_rate(self) -> None:
        r = metal_run(("--epochs", "3"))
        got = timing.breakdown(r)
        self.assertAlmostEqual(got["physics_frames_per_s"], 3 * r.steady_sps)
        self.assertEqual(got["replay_factor"], 3.0)
        self.assertAlmostEqual(got["optimizer_samples_per_s"], 3.0 * r.steady_sps)

    def test_metalpuffer_trains_two_epochs_by_default(self) -> None:
        self.assertEqual(timing.replay_factor(metal_run()), 2.0)


class PufferBreakdownTest(unittest.TestCase):
    def bins(self) -> list[dict]:
        # 50 logging intervals of 0.6 s and 2 rollouts each; each spends 0.45 s in rollout and 0.15 s training.
        out = [puffer_bin(2 * BATCH * (k + 1), 0.6 * (k + 1), 0.45, 0.15) for k in range(49)]
        out.append(puffer_bin(BUDGET, 30.0, 0.30, 0.30))  # the final snapshot differs
        return out

    def test_shares_of_the_profiled_time_give_per_rollout_times(self) -> None:
        bins = self.bins()
        got = timing.breakdown(puffer_run(bins))
        self.assertEqual(got["source"], "calculated")
        window = [b for b in bins if b["agent_steps"] > 10 * BATCH]  # bin 4, at 10% of the budget, starts it
        rollout = sum(b["perf/rollout"] for b in window)
        share = rollout / sum(b["perf/rollout"] + b["perf/train"] for b in window)
        sps = 2 * BATCH / 0.6
        self.assertAlmostEqual(got["rollout_share"], share)
        self.assertAlmostEqual(got["rollout_ms"], 1000.0 * share * BATCH / sps)
        self.assertAlmostEqual(got["update_ms"], 1000.0 * (1 - share) * BATCH / sps)
        self.assertAlmostEqual(got["rollout_rate"], sps / share)
        self.assertAlmostEqual(got["rollout_parts"]["eval_model"], 0.5)
        self.assertAlmostEqual(got["rollout_parts"]["eval_env"], 0.4)

    def test_repeated_tail_bins_are_counted_once(self) -> None:
        # With fewer log entries than bins, PufferLib fills the remaining bins with copies of the last one.
        bins = self.bins()
        padded = bins + [dict(bins[-1]) for _ in range(20)]
        self.assertAlmostEqual(timing.breakdown(puffer_run(padded))["rollout_share"],
                               timing.breakdown(puffer_run(bins))["rollout_share"])

    def test_replay_factor_follows_pufferlib_minibatch_count(self) -> None:
        shipped = {"train": {"replay_ratio": "1.88528275", "minibatch_size": "65536"}}
        self.assertEqual(timing.replay_factor(puffer_run(self.bins(), shipped)), 1.5)  # int(3.77) = 3 of 2
        track_a = {"train": {"replay_ratio": "1", "minibatch_size": "65536"}}
        self.assertEqual(timing.replay_factor(puffer_run(self.bins(), track_a)), 1.0)
        starved = {"train": {"replay_ratio": "0.25", "minibatch_size": "65536"}}
        self.assertEqual(timing.replay_factor(puffer_run(self.bins(), starved)), 0.0)  # int(0.5) = 0 minibatches

    def test_without_a_resolved_configuration_the_replay_factor_is_unknown(self) -> None:
        got = timing.breakdown(puffer_run(self.bins()))
        self.assertIsNone(got["replay_factor"])
        self.assertIsNone(got["optimizer_samples_per_s"])


class MissingTest(unittest.TestCase):
    def test_a_run_without_an_engine_log_has_no_breakdown(self) -> None:
        got = timing.breakdown(make_run("metalpuffer", (), {}))
        self.assertIsNone(got["rollout_ms"])
        self.assertIsNone(got["physics_frames_per_s"])


class OutsideTheClockTest(unittest.TestCase):
    """Cold start and the rest of the time outside the engine's clock, reported apart from the steady rate (plan
    section 7)."""

    def test_time_outside_the_engine_clock_is_wall_time_less_the_clock(self) -> None:
        r = metal_run()
        self.assertAlmostEqual(timing.breakdown(r)["non_training_s"], r.wall_s - r.log_points[-1][1])

    def test_cold_start_is_anchored_on_the_first_checkpoint(self) -> None:
        r = metal_run()
        steps = BATCH * 10
        first = Checkpoint(steps=steps, mtime=r.launch_wall + 2.5 + r.engine_time_at(steps), final=False, score=None)
        later = Checkpoint(steps=BUDGET, mtime=r.exit_wall - 0.1, final=True, score=None)
        got = timing.breakdown(dataclasses.replace(r, checkpoints=(first, later)))
        self.assertAlmostEqual(got["startup_s"], 2.5)

    def test_a_run_without_checkpoints_has_no_cold_start(self) -> None:
        self.assertNotIn("startup_s", timing.breakdown(metal_run()))

    def test_a_run_without_an_engine_log_has_no_time_outside_its_clock(self) -> None:
        self.assertIsNone(timing.breakdown(make_run("metalpuffer", (), {}))["non_training_s"])


if __name__ == "__main__":
    unittest.main()
