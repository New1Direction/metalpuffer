"""Tests for the interleaved speed comparison (optimization/speed_compare.py).

Run from the repository root: python3 bench/cross-platform/tests/test_speed_compare.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import steady_rate  # noqa: E402
from optimization import phases, speed_compare  # noqa: E402
from optimization.run_profile import TUNED_PATH  # noqa: E402
from runner import jobs  # noqa: E402

TRACKS = jobs.load_tracks()
TUNED = json.loads(TUNED_PATH.read_text())


def rows(points: list[tuple[int, float, float]]) -> list[dict]:
    learned = dict.fromkeys(speed_compare.LEARNED, 0.0)
    return [{**learned, "steps": s, "elapsed_s": t, "train_ms": u} for s, t, u in points]


class SteadyRateTest(unittest.TestCase):
    def test_the_window_starts_at_the_first_point_at_or_after_a_tenth_of_the_budget(self):
        self.assertEqual(steady_rate([(0, 0.0), (5, 1.0), (10, 2.0), (100, 11.0)], 100), 10.0)

    def test_no_window_gives_no_rate(self):
        self.assertIsNone(steady_rate([(5, 1.0)], 100))
        self.assertIsNone(steady_rate([(10, 1.0)], 100))


class CommandTest(unittest.TestCase):
    def test_each_configuration_is_the_confirmatory_command_with_a_shorter_budget_and_its_named_flags(self):
        for name, (arm, rollouts, values) in speed_compare.CONFIGS.items():
            with self.subTest(name=name):
                run_dir = Path("bench/cross-platform/build/x")
                cmd = speed_compare.config_command(name, TRACKS, TUNED, "./metalpuffer", run_dir)
                base = phases.confirmatory_command(TRACKS, TUNED, arm, "./metalpuffer", run_dir)
                self.assertEqual(len(cmd), len(base))
                changed = {base[i - 1] for i in range(1, len(cmd)) if cmd[i] != base[i]}
                job = phases._job(TRACKS, TUNED, arm)
                shorter = rollouts * job.batch != jobs.budget_steps(TRACKS, job.batch)  # track_a runs its full budget
                self.assertEqual(changed, {*values, *(["--total-steps"] if shorter else [])})
                self.assertEqual(int(cmd[cmd.index("--total-steps") + 1]), rollouts * job.batch)
                for flag, value in values.items():
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_the_arms_that_save_checkpoints_in_the_benchmark_save_them_here(self):
        run_dir = Path("bench/cross-platform/build/x")
        for name in ("tuned", "defaults"):
            cmd = speed_compare.config_command(name, TRACKS, TUNED, "./metalpuffer", run_dir)
            self.assertIn("--save-every", cmd)
            self.assertEqual(cmd[cmd.index("--save") + 1], str(run_dir / "ck"))

    def test_a_flag_the_command_lacks_is_refused(self):
        with self.assertRaisesRegex(ValueError, "--nope"):
            speed_compare.with_values(["./metalpuffer", "--hidden", "32"], {"--nope": "1"})


class OrderTest(unittest.TestCase):
    def test_each_mode_runs_first_in_half_the_repeats_and_the_configuration_order_reverses(self):
        order = speed_compare.run_order(["a", "b"], 4)
        self.assertEqual(order[:8], [(1, "a", "default"), (1, "a", "option"), (1, "b", "default"), (1, "b", "option"),
                                     (2, "b", "option"), (2, "b", "default"), (2, "a", "option"), (2, "a", "default")])
        self.assertEqual(Counter((c, m) for r, c, m in order), {("a", "default"): 4, ("a", "option"): 4,
                                                                ("b", "default"): 4, ("b", "option"): 4})
        firsts = Counter((c, m) for i, (r, c, m) in enumerate(order) if i % 2 == 0)
        self.assertEqual(firsts, {("a", "default"): 2, ("a", "option"): 2, ("b", "default"): 2, ("b", "option"): 2})

    def test_an_odd_number_of_repeats_is_refused_as_it_cannot_balance_the_order(self):
        with self.assertRaisesRegex(ValueError, "even"):
            speed_compare.run_order(["a"], 3)


class LogTest(unittest.TestCase):
    def test_a_run_s_log_and_output_are_kept_and_its_checkpoints_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, dest = Path(tmp) / "run", Path(tmp) / "out" / "tuned-default-r1"
            (run_dir / "ck").mkdir(parents=True)
            for name, text in (("train.jsonl", "{}\n"), ("stdout.log", "done\n"), ("ck/ck.000001", "weights")):
                (run_dir / name).write_text(text)
            speed_compare.keep_logs(run_dir, dest)
            self.assertEqual(sorted(p.name for p in dest.iterdir()), ["stdout.log", "train.jsonl"])
            self.assertEqual((dest / "train.jsonl").read_text(), "{}\n")


class StatsTest(unittest.TestCase):
    def test_a_run_s_rate_covers_the_steady_window_only(self):
        stats = speed_compare.run_stats(rows([(5, 0.5, 900.0), (20, 2.0, 100.0), (60, 4.0, 300.0),
                                              (100, 6.0, 200.0)]))
        self.assertEqual((stats["steps"], stats["steady_sps"]), (100, 20.0))

    def test_the_results_checksum_ignores_times_and_episode_order_and_catches_the_last_bit_of_a_result(self):
        row = {"elapsed_s": 1.0, "sps": 10.0, "ep_return": 3.0, **{k: 0.1 for k in speed_compare.LEARNED}}
        same = {**row, "elapsed_s": 2.0, "sps": 5.0, "ep_return": 4.0}
        self.assertEqual(speed_compare.results_sha256([row]), speed_compare.results_sha256([same]))
        changed = {**row, "kl": math.nextafter(0.1, 1.0)}
        self.assertNotEqual(speed_compare.results_sha256([row]), speed_compare.results_sha256([changed]))

    def test_an_option_whose_runs_logged_other_results_is_marked_speed_only(self):
        runs = [{"config": "c", "mode": m, "steady_sps": v, "results_sha256": h}
                for m, v, h in (("default", 10.0, "a"), ("option", 99.0, "b"))]
        result = speed_compare.compare(runs)
        self.assertFalse(result["c"]["same_results"])
        self.assertIn("NO: speed only", speed_compare.summary_md({"MP_X": "1"}, result))

    def test_the_ratio_is_the_option_s_median_rate_over_the_default_s(self):
        runs = [{"config": "c", "mode": m, "steady_sps": v, "results_sha256": "a"}
                for m, v in (("default", 10.0), ("option", 12.0), ("default", 20.0), ("option", 13.0),
                             ("default", 30.0), ("option", 99.0))]
        self.assertAlmostEqual(speed_compare.compare(runs)["c"]["ratio_of_medians"], 13.0 / 20.0)


if __name__ == "__main__":
    unittest.main()
