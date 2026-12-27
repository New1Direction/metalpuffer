#!/usr/bin/env python3
"""Tests for the rules of confirm.py. No GPU needed. Run them with a Python that has numpy."""
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm

N = 1_000


def arm(wins=100, score=0.8, weak=0, weak_wins=50):
    return [dict(arm="x", seed=i, wins=weak_wins if i < weak else wins, mean_return=score+(i % 7)*0.001)
            for i in range(N)]


class JudgeTest(unittest.TestCase):
    def problems(self, control, shorter, confirmed=N):
        return confirm.judge(control, shorter, confirmed)[0]

    def test_equal_arms_pass(self):
        self.assertEqual(self.problems(arm(), arm()), [])

    def test_the_99_percent_rule_is_exact(self):
        self.assertEqual(self.problems(arm(), arm(weak=10, weak_wins=94)), [])
        self.assertIn("only 989", self.problems(arm(), arm(weak=11, weak_wins=94))[0])

    def test_a_return_loss_over_two_percent_fails(self):
        self.assertEqual(self.problems(arm(), arm(score=0.79)), [])
        self.assertIn("return ratio", self.problems(arm(), arm(score=0.78))[0])

    def test_a_win_loss_over_two_points_fails(self):
        self.assertEqual(self.problems(arm(), arm(wins=99)), [])
        self.assertIn("points lower", self.problems(arm(), arm(wins=97))[0])

    def test_one_unconfirmed_policy_fails(self):
        self.assertIn("Farama", self.problems(arm(), arm(), confirmed=N-1)[0])

    def test_a_weak_control_makes_the_study_invalid(self):
        self.assertIn("invalid", self.problems(arm(weak=11), arm())[0])

    def test_different_seeds_fail(self):
        self.assertIn("different seeds", self.problems(arm(), arm()[1:])[0])


class FileTest(unittest.TestCase):
    def test_policy_file_is_reproducible(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder)/name/"p.csv.gz" for name in "ab"]
            for f in files:
                confirm.write_policies(f, (arm(), arm()))
            self.assertEqual(files[0].read_bytes(), files[1].read_bytes())
            self.assertEqual(len(gzip.decompress(files[0].read_bytes()).splitlines()), 2*N+1)


if __name__ == "__main__":
    unittest.main()
