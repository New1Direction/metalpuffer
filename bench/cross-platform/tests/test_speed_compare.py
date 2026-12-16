"""Tests for the interleaved speed comparison (optimization/speed_compare.py).

Run from the repository root: python3 bench/cross-platform/tests/test_speed_compare.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import steady_rate  # noqa: E402
from optimization import phases, speed_compare  # noqa: E402
from optimization.run_profile import TUNED_PATH  # noqa: E402
from runner import jobs  # noqa: E402

TRACKS = jobs.load_tracks()
TUNED = json.loads(TUNED_PATH.read_text())


def rows(points: list[tuple[int, float, float]]) -> list[dict]:
    return [{"steps": s, "elapsed_s": t, "train_ms": u} for s, t, u in points]


class SteadyRateTest(unittest.TestCase):
    def test_the_window_starts_at_the_first_point_at_or_after_a_tenth_of_the_budget(self):
        self.assertEqual(steady_rate([(0, 0.0), (5, 1.0), (10, 2.0), (100, 11.0)], 100), 10.0)

    def test_no_window_gives_no_rate(self):
        self.assertIsNone(steady_rate([(5, 1.0)], 100))
        self.assertIsNone(steady_rate([(10, 1.0)], 100))


class CommandTest(unittest.TestCase):
    def test_each_configuration_changes_only_the_budget_and_its_named_flags(self):
        for name, (arm, rollouts, values) in speed_compare.CONFIGS.items():
            with self.subTest(name=name):
                run_dir = Path("bench/cross-platform/build/x")
                cmd = speed_compare.config_command(name, TRACKS, TUNED, "./metalpuffer", run_dir)
                base = phases.profile_command(TRACKS, TUNED, arm, "./metalpuffer", run_dir, rollouts)
                self.assertEqual(len(cmd), len(base))
                changed = {base[i - 1] for i in range(1, len(cmd)) if cmd[i] != base[i]}
                self.assertEqual(changed, set(values))
                for flag, value in values.items():
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_a_flag_the_command_lacks_is_refused(self):
        with self.assertRaisesRegex(ValueError, "--nope"):
            speed_compare.with_values(["./metalpuffer", "--hidden", "32"], {"--nope": "1"})


class StatsTest(unittest.TestCase):
    def test_a_run_s_rate_and_update_time_cover_the_steady_window_only(self):
        stats = speed_compare.run_stats(rows([(5, 0.5, 900.0), (20, 2.0, 100.0), (60, 4.0, 300.0),
                                              (100, 6.0, 200.0)]))
        self.assertEqual(stats["steps"], 100)
        self.assertEqual(stats["steady_sps"], 20.0)
        self.assertEqual(stats["update_ms"], 200.0)

    def test_the_ratio_is_the_option_s_median_rate_over_the_default_s(self):
        runs = [{"config": "c", "mode": m, "steady_sps": v, "update_ms": 1.0}
                for m, v in (("default", 10.0), ("option", 12.0), ("default", 20.0), ("option", 13.0),
                             ("default", 30.0), ("option", 99.0))]
        self.assertAlmostEqual(speed_compare.compare(runs)["c"]["ratio_of_medians"], 13.0 / 20.0)


if __name__ == "__main__":
    unittest.main()
