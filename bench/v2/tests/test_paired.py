"""Tests for bench/v2/paired.py: two rows trained at the same seeds, compared seed by seed.

Run from the repository root: python3 bench/v2/tests/test_paired.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import paired  # noqa: E402


def row(name: str, scores: dict[int, float | None], metric: str = "eval_score") -> dict:
    return {"row": name, "runs": [{"seed": seed, metric: value} for seed, value in scores.items()]}


class PairedComparisonTest(unittest.TestCase):
    def test_differences_are_option_minus_base_on_the_seeds_both_rows_hold(self) -> None:
        base = row("base", {1: 10.0, 2: 20.0, 3: 30.0})
        option = row("option", {2: 25.0, 3: 31.0, 4: 99.0})

        result = paired.paired_comparison(base, option, "eval_score")

        self.assertEqual(result["seeds"], [2, 3])
        self.assertEqual(result["diffs"], [5.0, 1.0])
        self.assertEqual(result["mean_diff"], 3.0)
        self.assertEqual((result["base_mean"], result["option_mean"]), (25.0, 28.0))

    def test_identical_rows_show_no_difference(self) -> None:
        scores = {1: 700.5, 2: 650.25, 3: 801.0}

        result = paired.paired_comparison(row("a", scores), row("b", scores), "eval_score")

        self.assertEqual(result["diffs"], [0.0, 0.0, 0.0])
        self.assertEqual(result["signflip_p"], 1.0)
        self.assertEqual(result["t"]["p"], 1.0)

    def test_float_noise_in_a_difference_is_not_a_difference(self) -> None:
        base = row("a", {1: 0.3, 2: 1.0})
        option = row("b", {1: 0.1 + 0.2, 2: 1.0})

        result = paired.paired_comparison(base, option, "eval_score")

        self.assertEqual(result["diffs"], [0.0, 0.0])
        self.assertEqual(result["signflip_p"], 1.0)

    def test_the_sign_flip_test_is_exact_and_two_sided(self) -> None:
        base = row("a", {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0})
        option = row("b", {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0})

        result = paired.paired_comparison(base, option, "eval_score")

        self.assertEqual(result["signflip_p"], 2 / 16)  # only all-plus and all-minus reach the observed sum
        self.assertAlmostEqual(result["t"]["t"], 3.872983, places=5)
        self.assertLess(result["t"]["ci"][0], 2.5)
        self.assertGreater(result["t"]["ci"][1], 2.5)
        self.assertLessEqual(result["bootstrap_ci"][0], 2.5)
        self.assertGreaterEqual(result["bootstrap_ci"][1], 2.5)

    def test_a_shared_seed_without_the_metric_is_an_error_not_a_dropped_pair(self) -> None:
        base = row("base", {1: 10.0, 2: 20.0, 3: 30.0})
        option = row("option", {1: 11.0, 2: None, 3: 31.0})

        with self.assertRaisesRegex(ValueError, r"option: no eval_score at seeds \[2\]"):
            paired.paired_comparison(base, option, "eval_score")

    def test_fewer_than_two_shared_seeds_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "share 1 seed"):
            paired.paired_comparison(row("a", {1: 1.0, 2: 2.0}), row("b", {2: 3.0, 5: 4.0}), "eval_score")

    def test_another_metric_can_be_compared(self) -> None:
        base = row("a", {1: 5.0, 2: 6.0}, metric="train_return")
        option = row("b", {1: 6.0, 2: 9.0}, metric="train_return")

        self.assertEqual(paired.paired_comparison(base, option, "train_return")["diffs"], [1.0, 3.0])


class LearningKeptTest(unittest.TestCase):
    """Phase 2's learning check (the brief: "p > 0.1 two-sided check against Phase 1 returns across 12 seeds")."""

    def test_no_detectable_difference_keeps_learning(self) -> None:
        kept, why = paired.learning_kept({"mean_diff": -4.0, "signflip_p": 0.4, "n": 12})

        self.assertTrue(kept)
        self.assertIn("p = 0.4", why)

    def test_a_detectable_drop_does_not(self) -> None:
        kept, _ = paired.learning_kept({"mean_diff": -40.0, "signflip_p": 0.02, "n": 12})

        self.assertFalse(kept)

    def test_a_detectable_gain_is_not_a_degradation(self) -> None:
        kept, why = paired.learning_kept({"mean_diff": 40.0, "signflip_p": 0.02, "n": 12})

        self.assertTrue(kept)
        self.assertIn("higher", why)

    def test_fewer_than_twelve_pairs_cannot_pass(self) -> None:
        kept, why = paired.learning_kept({"mean_diff": 0.0, "signflip_p": 1.0, "n": 5})

        self.assertFalse(kept)
        self.assertIn("12", why)


if __name__ == "__main__":
    unittest.main()
