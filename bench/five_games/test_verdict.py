"""Synthetic scores only. No trainer, game, or benchmark seeds are used."""
import json
import unittest

from verdict import GAMES, calibrate, general, judge


class Calibration(unittest.TestCase):
    def test_target_uses_both_medians_and_allows_negative_scores(self):
        low = [-100, -10, -10, -10, -9, -7, -7, -7, -7, -5]
        high = [-5, -4, -4, -4, 1, 3, 3, 3, 3, 100]
        result = calibrate(low, high)
        self.assertEqual(result["untrained_median"], -8)
        self.assertEqual(result["stock_median"], 2)
        self.assertEqual(result["stock_above_untrained"], 9)
        self.assertEqual(result["target"], 1)
        self.assertIsNone(result["reason"])

    def test_rounding_does_not_turn_an_exact_tie_into_a_miss(self):
        target = calibrate([-8] * 10, [4] * 10)["target"]
        self.assertEqual(target, 2.8)
        self.assertTrue(judge(target, [2.8] * 10)["learned"])

    def test_finite_scores_produce_finite_json(self):
        result = calibrate([-1e308] * 10, [1e308] * 10)
        verdict = judge(result["target"], [1e308] * 10)
        json.dumps([result, verdict], allow_nan=False)

    def test_stock_must_strictly_clear_the_best_untrained_score(self):
        result = calibrate([0] * 9 + [5], [5] * 2 + [100] * 8)
        self.assertEqual(result["stock_above_untrained"], 8)
        self.assertIsNone(result["target"])
        self.assertTrue(result["reason"])

    def test_failed_calibration_has_no_target_even_with_nine_wins(self):
        for block in ("untrained", "stock"):
            with self.subTest(block=block):
                scores = dict(untrained=[0] * 10, stock=[1] * 10)
                scores[block][0] = None
                result = calibrate(**scores)
                self.assertEqual(result[block + "_failures"], 1)
                self.assertIsNone(result[block + "_median"])
                self.assertIsNone(result["target"])
                self.assertTrue(result["reason"])


class Verdict(unittest.TestCase):
    def test_nine_ties_pass_and_a_failure_stays_in_the_count(self):
        result = judge(0, [0] * 9 + [None])
        self.assertTrue(result["learned"])
        self.assertEqual((result["passed"], result["runs"], result["failures"]), (9, 10, 1))
        self.assertFalse(judge(0, [0] * 8 + [None, None])["learned"])

    def test_eight_high_scores_cannot_offset_two_misses(self):
        result = judge(1, [0.99, -2] + [50] * 8)
        self.assertEqual((result["median"], result["worst"]), (50, -2))
        self.assertEqual((result["passed"], result["failures"]), (8, 0))
        self.assertFalse(result["learned"])

    def test_all_failed_scores_and_unavailable_target(self):
        failed = judge(1, [None] * 10)
        self.assertEqual(failed["failures"], 10)
        self.assertIsNone(failed["median"])
        self.assertIsNone(failed["worst"])
        for result in (failed, judge(None, [10] * 10)):
            self.assertFalse(result["learned"])
            self.assertEqual(result["passed"], 0)
            json.dumps(result, allow_nan=False)

    def test_four_games_are_required_even_when_one_has_no_verdict(self):
        results = {game: judge(1, [1] * 10) for game in GAMES}
        results["enduro"] = judge(None, [1] * 10)
        self.assertTrue(general(results))
        results["drone"] = judge(2, [1] * 10)
        self.assertFalse(general(results))

    def test_cannot_drop_a_game_add_another_or_count_a_string_as_a_win(self):
        results = {game: judge(1, [1] * 10) for game in GAMES}
        with self.assertRaises(ValueError):
            general(dict(results, breakout=results["pong"]))
        with self.assertRaises(ValueError):
            general(dict(results, pong={"learned": "false"}))
        del results["pong"]
        with self.assertRaises(ValueError):
            general(results)

    def test_blocks_require_ten_finite_scores_or_explicit_failures(self):
        valid = [1] * 10
        for bad in ([1] * 9, [1] * 11, [False] * 10, ["1"] * 10, [float("nan")] * 10):
            with self.subTest(scores=bad):
                with self.assertRaises(ValueError):
                    calibrate(bad, valid)
                with self.assertRaises(ValueError):
                    calibrate(valid, bad)
                with self.assertRaises(ValueError):
                    judge(1, bad)
        with self.assertRaises(ValueError):
            judge(float("inf"), valid)


if __name__ == "__main__":
    unittest.main()
