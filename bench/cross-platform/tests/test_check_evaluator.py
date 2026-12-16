"""Tests for runner/check_evaluator.py: reading MetalPuffer's --eval output and the pass rule. CPU only.

Run from the repo root:
    python3 -m unittest discover -s bench/cross-platform/tests -p 'test_check_evaluator.py'
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import check_evaluator as ce  # noqa: E402

# The two lines src/ppo.mm prints at the end of --eval, with a custom metric after mean_len as Breakout has.
EVAL_STDOUT = (
    "[metalpuffer] Loaded checkpoint\n"
    "\n[metalpuffer] Eval puffer_breakout (gpu, stochastic, fp16, diff=0.00): 12800 episodes in 95.125s (81234 SPS)\n"
    "  return = 78.250 +/- 39.000  [min=2.000, max=416.000]  |  mean_len = 961.5  |  perf=0.091  |  frames=2884.500\n"
)


class ParseEvalTest(unittest.TestCase):
    def test_reads_the_summary_and_converts_to_the_sample_sd(self):
        r = ce.parse_metalpuffer_eval(EVAL_STDOUT)
        self.assertEqual((r["episodes"], r["mode"]), (12800, "gpu, stochastic, fp16, diff=0.00"))
        self.assertEqual((r["score_mean"], r["score_min"], r["score_max"], r["steps_mean"]), (78.25, 2.0, 416.0, 961.5))
        self.assertTrue(math.isclose(r["score_sd"], 39.0 * math.sqrt(12800 / 12799), rel_tol=1e-12))
        self.assertEqual(r["seconds"], 95.125)

    def test_a_deterministic_eval_is_refused(self):
        with self.assertRaisesRegex(ValueError, "stochastic"):
            ce.parse_metalpuffer_eval(EVAL_STDOUT.replace("stochastic", "deterministic"))

    def test_output_without_the_summary_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no eval summary"):
            ce.parse_metalpuffer_eval("[metalpuffer] Loaded checkpoint\n")
        with self.assertRaisesRegex(ValueError, "no eval summary"):
            ce.parse_metalpuffer_eval(EVAL_STDOUT.splitlines()[2])


class ArchArgsTest(unittest.TestCase):
    def test_keeps_only_the_network_shape(self):
        args = ["--hidden", "128", "--layers", "5", "--num-envs", "16384", "--lr", "0.002", "--arch", "mingru"]
        self.assertEqual(ce.arch_args(args), ["--arch", "mingru", "--hidden", "128", "--layers", "5"])

    def test_a_missing_flag_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "--layers"):
            ce.arch_args(["--hidden", "128", "--arch", "mlp"])


class VerdictTest(unittest.TestCase):
    EVALUATOR = {"score_mean": 80.0, "score_sd": 40.0, "episodes": 4096}

    def gpu(self, mean):
        return {"score_mean": mean, "score_sd": 40.0, "episodes": 12800}

    def test_a_small_difference_is_equivalent_within_five_percent(self):
        v = ce.verdict(self.gpu(80.5), self.EVALUATOR)
        self.assertEqual((v["margin"], v["equivalent"]), ((-4.0, 4.0), True))
        self.assertAlmostEqual(v["diff"], 0.5)

    def test_a_difference_near_the_margin_is_not(self):
        v = ce.verdict(self.gpu(76.5), self.EVALUATOR)
        self.assertFalse(v["equivalent"])
        self.assertLess(v["ci"][0], -4.0)

    def test_the_margin_follows_the_evaluator_mean(self):
        self.assertEqual(ce.verdict(self.gpu(16.0), dict(self.EVALUATOR, score_mean=16.0))["margin"], (-0.8, 0.8))


if __name__ == "__main__":
    unittest.main()
