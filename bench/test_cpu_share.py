#!/usr/bin/env python3
"""Tests for the CPU share (src/cpu_share.mm) in the training loop, at minibatches too small for its split.

Run from the repo root after `make`:  python3 -m unittest bench/test_cpu_share.py -v
Each test runs a short training (under 1 s) on the GPU.
"""
import math
import unittest

from bench.test_instrumentation import SELF_PLAY, SINGLE, final_line, run

ITERS = 100
BPTT = 2
METRICS = ("pg_loss", "vf_loss", "entropy", "kl", "clipfrac", "grad_norm")


def small_run(num_envs: int, minibatches: int) -> list[str]:
    """A's network on the squared env, with minibatches of num_envs * BPTT / minibatches samples."""
    return ["--env", "squared", "--arch", "mlp", "--layers", "1", "--hidden", "64", "--epochs", "1",
            "--minibatches", str(minibatches), "--num-envs", str(num_envs), "--bptt", str(BPTT),
            "--total-steps", str(ITERS * num_envs * BPTT), "--no-tui"]


class CpuShareModeTests(unittest.TestCase):
    def test_deferred_work_is_opt_in_for_self_play(self) -> None:
        for args, overrides, expected_lag in (
                (SELF_PLAY, {}, False), (SELF_PLAY, {"MP_CPU_LAG": "1"}, True),
                (SINGLE, {}, True), (SINGLE, {"MP_CPU_LAG": "0"}, False)):
            with self.subTest(self_play="--self-play" in args, overrides=overrides):
                out, _ = run(args, {"MP_CPU_SHARE_DEBUG": "1", **overrides})
                self.assertIn("NaNs=NO", final_line(out))
                self.assertIn("CPU share:", out)
                self.assertEqual("[cpu-share] lag:" in out, expected_lag)
                if not expected_lag:
                    self.assertIn("[cpu-share] sync:", out)

    def test_gpu_only_overrides_lag(self) -> None:
        out, _ = run(SELF_PLAY, {"MP_CPU_SHARE": "0", "MP_CPU_LAG": "1", "MP_CPU_SHARE_DEBUG": "1"})
        self.assertIn("NaNs=NO", final_line(out))
        self.assertNotIn("CPU share:", out)
        self.assertNotIn("[cpu-share]", out)


class CpuShareSmallMinibatchTests(unittest.TestCase):
    def assert_trains_to_the_end(self, args: list[str], env: dict[str, str] | None = None) -> None:
        out, recs = run(args, env)
        self.assertIn("CPU share:", out, "the CPU share should be on")
        self.assertIn("NaNs=NO", final_line(out))
        self.assertTrue(recs, "no log records")
        self.assertEqual(recs[-1]["steps"], int(args[args.index("--total-steps") + 1]))
        for rec in recs:
            for name in METRICS:
                self.assertTrue(math.isfinite(rec[name]), f"{name} at iteration {rec['iter']}: {rec[name]}")

    def test_default_share_trains_a_32_sample_minibatch(self) -> None:
        # The deferred part starts at a 0.30 share, which leaves the GPU no 32-sample tile, and nothing has been
        # deferred into the first update yet: the update must not average over zero samples.
        self.assert_trains_to_the_end(small_run(num_envs=16, minibatches=1))

    def test_fixed_share_trains_minibatches_too_small_for_a_gpu_tile(self) -> None:
        # At a 0.85 share a 64-sample minibatch leaves the GPU no tile: the first minibatch must stay whole, and
        # the second one is trained by the CPU alone.
        self.assert_trains_to_the_end(small_run(num_envs=64, minibatches=2), {"MP_CPU_SHARE": "0.85"})


if __name__ == "__main__":
    unittest.main()
