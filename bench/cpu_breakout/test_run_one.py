"""Tests for the CPU-only launcher. No build is needed."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_one


def row(game, score=864, truncated=0):
    return struct.pack("<5i", game, score, 3000, 1000, truncated)


def log(rollouts, **changes):
    rows = [dict(iter=i, steps=16384 * i, elapsed_s=i / 1000, sps=1e7) for i in range(1, rollouts + 1)]
    rows[-1] = rows[-1] | changes
    return rows


class Command(unittest.TestCase):
    def test_runs_the_recipe_of_the_final_test(self):
        args = run_one.command(7, Path("out"))
        self.assertEqual(args[args.index("--total-steps") + 1], str(16384 * 80))
        self.assertEqual(args[args.index("--workers") + 1], "9")
        self.assertEqual(args[args.index("--inputs") + 1], "8")
        self.assertEqual(args[args.index("--hidden") + 1], "24")
        self.assertEqual(args[args.index("--seed") + 1], "7")


class Games(unittest.TestCase):
    def test_reads_one_row_per_game(self):
        self.assertEqual(run_one.games(row(0) + row(1, 5, 1), 2), [(0, 0, 864, 3000, 1000, 0), (1, 0, 5, 3000, 1000, 1)])

    def test_restores_the_shared_scorer_on_success_and_error(self):
        original = run_one.evaluate.sharded
        args = Path("weights"), 7, Path("episodes")
        with patch.object(run_one.evaluate, "score", side_effect=[{}, ValueError("bad output")]):
            self.assertEqual(run_one.score(*args), {})
            self.assertIs(run_one.evaluate.sharded, original)
            with self.assertRaisesRegex(ValueError, "bad output"):
                run_one.score(*args)
            self.assertIs(run_one.evaluate.sharded, original)

    def test_refuses_missing_games(self):
        with self.assertRaises(ValueError):
            run_one.games(row(0), 2)


class Training(unittest.TestCase):
    def test_accepts_a_complete_run(self):
        run_one.check_training(log(80), "NaNs=NO")

    def test_refuses_short_broken_or_unfinished_runs(self):
        for rows, output in ((log(79), "NaNs=NO"), (log(80, sps=float("nan")), "NaNs=NO"), (log(80), ""),
                             (log(80, steps=1), "NaNs=NO")):
            with self.assertRaises(ValueError):
                run_one.check_training(rows, output)


class Seeds(unittest.TestCase):
    def test_refuses_a_seed_the_scorer_cannot_use(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            run_one.run(-1, Path(tmp) / "new")


if __name__ == "__main__":
    unittest.main()
