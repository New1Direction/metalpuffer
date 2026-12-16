"""Tests for runner/native_check.py, which plays the evaluator check's checkpoints natively. A stand-in harness and a
stand-in converter stand for the parity harness and MetalPuffer, so the logic runs without a GPU or a trained policy.

Run from the repository root: python3 bench/cross-platform/tests/test_native_check.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from runner import envinfo, native_check  # noqa: E402
from test_evaluate import FAKE_CONVERTER, executable, touch  # noqa: E402
from test_native_eval_runner import STAND_IN  # noqa: E402

ENVS = 8
PROTOCOL = {"envs": ENVS, "episodes_per_env": 1, "seed": 900003, "max_steps": 36000}


class PlayCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "tuning" / "trial-10"
        touch(self.run_dir / "ck.000037748736", 1000.0)
        self.converter = executable(self.root / "metalpuffer", FAKE_CONVERTER)
        self.harness = executable(self.root / "harness", STAND_IN)
        self.configure(ref=10.0, nat=10.5)
        self.work = self.root / "work"
        self.work.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def configure(self, ref: float, nat: float, exit_status: int = 0) -> None:
        (self.root / "harness.json").write_text(json.dumps({"ref": ref, "nat": nat, "exit": exit_status,
                                                            "diverged": [3, -1, 7]}))

    def check(self, evaluated: float = 10.0) -> dict:
        """A check as runner/check_evaluator.py records it; the stand-in's reference side reports steps_mean 10."""
        ck = self.run_dir / "ck.000037748736"
        return {"run": "trial-10", "checkpoint": str(ck), "sha256": envinfo.sha256_file(ck),
                "evaluator": {"episodes": ENVS, "truncated": 0, "score_mean": evaluated, "score_sd": 3.0,
                              "steps_mean": 10.0},
                "metalpuffer_eval": {"score_mean": 10.4}}

    def play(self, check: dict) -> dict:
        return native_check.play_check(check, PROTOCOL, harness=self.harness, metalpuffer=self.converter,
                                       workdir=self.work, csv_path=self.root / "episodes.csv")

    def test_the_checkpoint_is_played_under_the_checks_protocol(self) -> None:
        got = self.play(self.check())
        argv = json.loads((self.root / "harness.argv").read_text())
        self.assertEqual([argv[argv.index(f) + 1] for f in ("--mode", "--envs", "--seed", "--max-steps")],
                         ["native", str(ENVS), "900003", "36000"])
        self.assertEqual((got["evaluator"], got["metalpuffer_eval"], got["native"]["score_mean"]), (10.0, 10.4, 10.5))
        self.assertEqual(got["divergence"], {"envs": ENVS, "diverged": 2, "median_step": 3})

    def test_the_run_is_left_as_it_was_and_no_temporary_path_is_kept(self) -> None:
        before = sorted(p.name for p in self.run_dir.iterdir())
        got = self.play(self.check())
        self.assertEqual(sorted(p.name for p in self.run_dir.iterdir()), before)
        self.assertNotIn(str(self.work), json.dumps(got))

    def test_a_reference_side_that_does_not_reproduce_the_checks_evaluator_stops_it(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "does not reproduce"):
            self.play(self.check(evaluated=10.25))

    def test_a_checkpoint_other_than_the_one_checked_stops_it_before_playing(self) -> None:
        check = {**self.check(), "sha256": "0" * 64}
        with self.assertRaisesRegex(RuntimeError, "not the checkpoint"):
            self.play(check)
        self.assertFalse((self.root / "harness.argv").exists())

    def test_an_unscorable_policy_is_recorded_with_its_error(self) -> None:
        self.configure(ref=10.0, nat=10.0, exit_status=3)
        got = self.play(self.check())
        self.assertEqual(got["report"]["error"], "nonfinite_logits")
        self.assertNotIn("paired", got)


class PairedIntervalTest(unittest.TestCase):
    def test_the_interval_is_of_native_minus_reference_per_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "episodes.csv"
            rows = [(0, 10, 11), (1, 20, 20), (2, 30, 32), (3, 40, 41)]  # differences 1, 0, 2, 1
            csv_path.write_text("env,reference_score,reference_steps,reference_truncated,native_score,native_steps,"
                                "native_truncated,diverged_at\n"
                                + "".join(f"{i},{r},5,0,{n},5,0,-1\n" for i, r, n in rows))
            got = native_check.paired_interval(csv_path)
        self.assertEqual((got["envs"], got["mean"]), (4, 1.0))
        self.assertAlmostEqual(got["sd"], 0.816496580927726)
        half = 3.182446305284263 * 0.816496580927726 / 2  # t(0.975, 3) * sd / sqrt(4)
        self.assertAlmostEqual(got["ci95"][0], 1.0 - half, places=6)
        self.assertAlmostEqual(got["ci95"][1], 1.0 + half, places=6)


if __name__ == "__main__":
    unittest.main()
