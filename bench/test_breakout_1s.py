"""Regression tests for the time and final-return checks. No GPU needed."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from statistics import median

SPEC = importlib.util.spec_from_file_location(
    "breakout_runner", Path(__file__).parent / "breakout_1s" / "run.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class TestBreakoutBenchmark(unittest.TestCase):
    def setUp(self):
        self.recipe = dict(seeds=900)
        self.rows = [
            dict(seed=seed, steps=900000, seconds=0.9, sps=1000000, nans=0, final=20, json_return=20)
            for seed in runner.seeds(self.recipe)
        ]

    def test_first_and_sustained(self):
        rows = [dict(iter=i, ep_return=r) for i, r in enumerate([19, 20, 19.99, 20, 21])]
        self.assertEqual(runner.crossings(rows), (rows[1], rows[3]))
        self.assertEqual(runner.crossings(rows[:3]), (rows[1], {}))
        self.assertEqual(runner.crossings(rows[:1]), ({}, {}))

    def test_final_score_no_rounding_or_peak(self):
        self.assertTrue(runner.passes(self.rows, self.recipe))
        self.rows[-1].update(peak=22, json_return=19.9999)
        self.assertFalse(runner.passes(self.rows, self.recipe))

    def test_strict_limits(self):
        self.rows[0]["seconds"] = 1.10
        self.assertFalse(runner.passes(self.rows, self.recipe))
        for row in self.rows:
            row["seconds"] = 1.00
        self.assertFalse(runner.passes(self.rows, self.recipe))

    def test_recorded_confirmation_series(self):
        # No selection from a larger block or substitution of an intermediate score.
        configs = runner.recipes()
        results = runner.HERE / "results"
        with (results / "runs.csv").open() as handle:
            data = list(csv.DictReader(handle))
        self.assertEqual({r["trial"] for r in data}, set(configs))
        for name, recipe in configs.items():
            runs = [r for r in data if r["trial"] == name]
            self.assertEqual([int(r["seed"]) for r in runs], list(runner.seeds(recipe)), name)
            if name not in (runner.WINNER + "_cold", runner.WINNER + "_warm"):
                continue
            numeric = [{k: float(v) for k, v in r.items() if k != "trial" and v} for r in runs]
            self.assertTrue(runner.passes(numeric, recipe), name)
            with (results / f"{name}_curve.csv").open() as handle:
                curve = list(csv.DictReader(handle))
            for r in runs:
                col = "s" + r["seed"]
                self.assertEqual(curve[-1][col + "_return"], r["json_return"])
                self.assertEqual(curve[-1][col + "_seconds"], r["seconds"])
                self.assertEqual(curve[-1]["steps"], r["steps"])

    def test_recorded_control_pairs(self):
        with (runner.HERE / "results" / "controls.csv").open() as f:
            rows = list(csv.DictReader(f))
        for config in ("A", "B"):

            def observations(label):
                group = [r for r in rows if r["label"] == label and r["config"] == config]
                self.assertTrue(all(r["nans"] == "0" for r in group))
                self.assertEqual([int(r["seed"]) for r in group], list(range(42, 52)))
                return (median(int(r["total_sps"]) for r in group), median(float(r["final"]) for r in group))

            speed, score = observations("base_" + runner.WINNER)
            after_speed, after_score = observations(runner.WINNER)
            self.assertGreaterEqual(after_speed, 0.98 * speed)
            self.assertGreaterEqual(after_score, score)

    def test_log_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            recipe = dict(name="test", flags="--num-envs 1000 --bptt 10 --total-steps 19999")
            first = dict(iter=1, steps=10000, elapsed_s=0.01, sps=1000000, ep_return=22)
            last = dict(iter=2, steps=20000, elapsed_s=0.02, sps=1000000, ep_return=19.99)
            (folder / "1.out").write_text(
                "CPU share: part of each FlashPPO minibatch\n"
                "[metalpuffer] Finished breakout (gpu-mlp-fp16): steps=20000 | time=0.02s | "
                "Total SPS=1000000 | Trained SPS=1000000 | final_ep_return=19.990 (peak=22.000) | NaNs=NO\n"
            )
            (folder / "1.wall").write_text("0.081")

            def read(*rows):
                (folder / "1.jsonl").write_text("\n".join(map(json.dumps, rows)))
                return runner.read_run(folder, recipe, 1)

            parsed = read(first, last)
            self.assertEqual(parsed["final"], 19.99)
            self.assertEqual(parsed["first_steps"], 10000)
            self.assertIsNone(parsed["sustained_steps"])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read(first)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                read(dict(first, kl=float("nan")), last)
            with self.assertRaisesRegex(ValueError, "disagree"):
                read(first, dict(last, ep_return=21))

    def test_bad_or_missing_runs(self):
        self.assertFalse(runner.passes(self.rows[:-1], self.recipe))
        self.assertFalse(runner.passes([self.rows[0]] * 10, self.recipe))
        self.rows[-1]["nans"] = 1
        self.assertFalse(runner.passes(self.rows, self.recipe))


if __name__ == "__main__":
    unittest.main()
