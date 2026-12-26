"""Tests for the pass/fail and reporting rules. No GPU or build is needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run

from summary import breakout, fourrooms, problems, slower


def launch(seed, score=850.0, trained=0.4, scored=0.9, ok=True):
    if not ok:
        return dict(seed=seed, ok=False, error="exit 1")
    return dict(seed=seed, ok=True, score=score, launch_to_exit_s=trained,
                launch_to_score_s=scored, truncated=0)


def population(seed, sps=32e6, success=1.0, wins=(1.0, 1.0), ok=True):
    if not ok:
        return dict(seed=seed, ok=False, error="timeout")
    return dict(seed=seed, ok=True, sps=sps, success=success, wins=list(wins),
                untrained=0.03, train_s=64.0, launch_to_exit_s=66.0, faults=0)


class Breakout(unittest.TestCase):
    def test_reports_median_worst_and_pass_count(self):
        rows = [launch(1, trained=0.3), launch(2, trained=0.4), launch(3, trained=0.8, score=701)]
        got = breakout(rows, target=700)
        self.assertEqual((got["runs"], got["reached_target"]), (3, 3))
        self.assertEqual(got["launch_to_exit_s"], dict(median=0.4, worst=0.8))
        self.assertEqual(got["score"]["lowest"], 701)
        self.assertTrue(got["passed"])

    def test_a_failed_launch_stays_in_the_count(self):
        got = breakout([launch(1), launch(2, ok=False)], target=700)
        self.assertEqual((got["runs"], got["finished"], got["reached_target"]), (2, 1, 1))
        self.assertFalse(got["passed"])

    def test_a_score_just_below_the_target_fails(self):
        got = breakout([launch(1), launch(2, score=699.99)], target=700)
        self.assertEqual(got["reached_target"], 1)
        self.assertFalse(got["passed"])

    def test_the_pass_mark_is_nine_in_ten(self):
        def block(misses):
            return [launch(i, score=600 if i < misses else 850) for i in range(30)]
        self.assertTrue(breakout(block(3), target=700)["passed"])
        self.assertFalse(breakout(block(4), target=700)["passed"])

    def test_every_launch_failing_gives_no_times(self):
        got = breakout([launch(1, ok=False)], target=700)
        self.assertIsNone(got["launch_to_exit_s"])
        self.assertFalse(got["passed"])

    def test_no_launches_is_an_error(self):
        with self.assertRaises(ValueError):
            breakout([], target=700)

    def test_a_repeated_seed_is_an_error(self):
        with self.assertRaises(ValueError):
            breakout([launch(1), launch(1)], target=700)


class LaunchResults(unittest.TestCase):
    @patch("run.subprocess.run")
    def test_missing_or_invalid_output_counts_as_a_failure(self, process):
        process.return_value.returncode = 0
        valid = dict(training_seed=1, score=840, episodes=1024, truncated=0, launch_to_exit_s=0.4,
                     launch_to_score_s=0.9, steps=100, mpw_sha256="a", episode_sha256="b")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = folder / "result.json"
            for data in (None, "{", "{}", "[]", json.dumps(dict(valid, training_seed=2)),
                         json.dumps(dict(valid, score=float("nan"))), json.dumps(dict(valid, episodes=999)),
                         json.dumps(dict(valid, launch_to_score_s=0.1))):
                with self.subTest(data=data):
                    if data is not None:
                        result.write_text(data)
                    failed = run.breakout_launch(1, folder, run.CPU_RECIPE)
                    self.assertFalse(failed["ok"])
                    self.assertEqual(failed["seed"], 1)
            result.write_text(json.dumps(valid))
            self.assertTrue(run.breakout_launch(1, folder, run.GPU_RECIPE)["ok"])


class FourRooms(unittest.TestCase):
    @patch("run.FOURROOMS_POLICIES", 2)
    @patch("run.subprocess.run")
    def test_invalid_groups_are_counted_and_later_groups_still_run(self, execute):
        def response(*rows):
            return run.subprocess.CompletedProcess([], 0, "\n".join(map(json.dumps, rows)), "")

        baseline = response(dict(type="summary", success=0.1, faults=0))
        policy = dict(type="policy", steps=1_000_000, seed=10, learner=0, eval_success=0.98,
                      eval_digest="a", eval_episodes=100, faults=0)
        other = dict(policy, seed=11, learner=1, eval_success=1.0, eval_digest="b")
        report = dict(type="summary", training_decisions=2_000_000, success=0.99,
                      sps=30e6, train_s=1, faults=0)
        for attempts in ([response()], [run.subprocess.TimeoutExpired([], 1800)],
                         [baseline, response(None)], [baseline, response(policy, policy, report)],
                         [baseline, response(policy, other, dict(report, success=1.0))],
                         [baseline, response(policy, dict(other, seed=12), report)],
                         [baseline, response(policy, dict(other, eval_episodes=10), report)]):
            with self.subTest(attempts=attempts):
                execute.side_effect = attempts
                failed = run.fourrooms_launch(10, None)
                self.assertFalse(failed["ok"])
                self.assertEqual(failed["seed"], 10)
        execute.side_effect = [baseline, response(other, policy, report)]
        row = run.fourrooms_launch(10, None)
        self.assertEqual(row["wins"], [0.98, 1.0])
        self.assertEqual(row["digests"], ["a", "b"])

    def test_counts_policies_across_launches(self):
        rows = [population(1, wins=[1.0, 0.95]), population(3, wins=[0.94, 1.0], sps=30e6)]
        got = fourrooms(rows, target=0.99, policy_target=0.95)
        self.assertEqual((got["policies"], got["policies_at_target"]), (4, 3))
        self.assertEqual(got["decisions_per_s"], dict(median=31e6, worst=30e6))
        self.assertEqual(got["lowest_policy"], 0.94)

    def test_one_weak_launch_fails_the_block(self):
        got = fourrooms([population(1), population(3, success=0.98)], target=0.99, policy_target=0.95)
        self.assertFalse(got["passed"])

    def test_a_failed_launch_fails_the_block(self):
        got = fourrooms([population(1), population(3, ok=False)], target=0.99, policy_target=0.95)
        self.assertEqual((got["runs"], got["finished"]), (2, 1))
        self.assertFalse(got["passed"])


class Verdict(unittest.TestCase):
    good = dict(passed=True, first_launch=dict(ok=True), original_scorer=dict(policies=1, identical=1))

    def test_passes_when_everything_agrees(self):
        self.assertEqual(problems(self.good), [])

    def test_a_crashed_first_launch_is_a_problem(self):
        self.assertEqual(len(problems(dict(self.good, first_launch=dict(ok=False)))), 1)

    def test_a_scorer_mismatch_is_a_problem(self):
        self.assertEqual(len(problems(dict(self.good, original_scorer=dict(policies=1, identical=0)))), 1)

    def test_nothing_checked_by_the_original_scorer_is_a_problem(self):
        self.assertEqual(len(problems(dict(self.good, original_scorer=dict(policies=0, identical=0)))), 1)


class Publish(unittest.TestCase):
    def test_keeps_the_worse_value(self):
        self.assertEqual(slower(0.40, 0.42, higher_is_better=False), 0.42)
        self.assertEqual(slower(853.4, 860.0, higher_is_better=True), 853.4)


if __name__ == "__main__":
    unittest.main()
