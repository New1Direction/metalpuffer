"""Tests for the phase profile's parser, grouping, rates and commands (optimization/phases.py).

Run from the repository root: python3 bench/cross-platform/tests/test_profile.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimization import phases  # noqa: E402
from runner import jobs  # noqa: E402

TRACKS = jobs.load_tracks()
RUN = Path("bench/cross-platform/build/profile_runs/x")
TUNED = {"engine": "metalpuffer", "trial": 10, "args": ["--hidden", "128", "--layers", "5", "--num-envs", "16384",
                                                         "--bptt", "256", "--epochs", "3", "--minibatches", "128"],
         "total_agents": 16384, "horizon": 256}

OUTPUT = """[metalpuffer] Env 'puffer_breakout': arch=mingru(L=4,H=32) | obs=118 (mlp) | action=discrete(3)
[profile] config: horizon=32 envs=4096 hidden=32 layers=4 epochs=1 minibatches=2 minibatch_samples=65536
[profile] GPU time per iteration over 47 iterations (154 encoders/iter; samples at encoder boundaries, 1 GPU tick = 1.000 ns):
[profile]   roll_body         4.660 ms/iter  20.3%
[profile]   bwd_scan          3.897 ms/iter  16.9%
[profile]   fwd_gemm          2.084 ms/iter   9.1%
[profile]   bwd_dx            2.883 ms/iter  12.5%
[profile]   bwd_dw            2.071 ms/iter   9.0%
[profile]   mystery           0.500 ms/iter   2.2%
[profile] sum   16.095 ms/iter | command buffers   16.500 ms/iter | coverage  97.5%
"""


def value_after(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


class ParseTest(unittest.TestCase):
    def test_every_phase_row_and_the_totals_are_read(self):
        parsed = phases.parse(OUTPUT)
        self.assertEqual(parsed["iterations"], 47)
        self.assertEqual(parsed["encoders_per_iter"], 154)
        self.assertEqual(parsed["phases"]["roll_body"], 4.660)
        self.assertEqual(len(parsed["phases"]), 6)
        self.assertEqual(parsed["sum_ms"], 16.095)
        self.assertEqual(parsed["command_buffer_ms"], 16.5)
        self.assertEqual(parsed["coverage_pct"], 97.5)
        self.assertIsNone(parsed["dropped"])

    def test_the_engine_s_update_shape_is_read_from_its_config_line(self):
        config = phases.parse(OUTPUT)["config"]
        self.assertEqual(config, {"horizon": 32, "envs": 4096, "hidden": 32, "layers": 4, "epochs": 1,
                                  "minibatches": 2, "minibatch_samples": 65536})

    def test_dropped_samples_are_reported_rather_than_ignored(self):
        text = OUTPUT + "[profile] dropped: 3 bad samples, 1 unresolved iterations, 20 encoders over capacity\n"
        self.assertEqual(phases.parse(text)["dropped"],
                         {"bad_samples": 3, "unresolved_iterations": 1, "encoders_over_capacity": 20})

    def test_a_run_that_profiled_nothing_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no iterations profiled"):
            phases.parse("[profile] no iterations profiled (run more than 3 iterations)\n")

    def test_a_run_without_profile_output_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no profile"):
            phases.parse("[metalpuffer] Finished\n")


class GroupTest(unittest.TestCase):
    def test_phases_add_up_by_group_and_unknown_labels_are_kept_apart(self):
        groups = phases.group(phases.parse(OUTPUT)["phases"])
        self.assertAlmostEqual(groups["layer_gemm"], 2.084 + 2.883 + 2.071)
        self.assertAlmostEqual(groups["scan"], 3.897)
        self.assertAlmostEqual(groups["rollout"], 4.660)
        self.assertAlmostEqual(groups["other"], 0.5)
        self.assertAlmostEqual(sum(groups.values()), 16.095)


class RateTest(unittest.TestCase):
    def test_layer_gemm_rates_count_each_layer_s_projection_once_per_minibatch_and_epoch(self):
        rates = phases.layer_gemm_tflops(phases.parse(OUTPUT))
        flop = 2 * 65536 * 32 * (3 * 32) * 4 * 1 * 2  # 2 N H 3H, for 4 layers, 1 epoch, 2 minibatches
        self.assertAlmostEqual(rates["fwd_gemm"], flop / 2.084e-3 / 1e12)
        self.assertAlmostEqual(rates["bwd_dw"], flop / 2.071e-3 / 1e12)
        self.assertEqual(set(rates), {"fwd_gemm", "bwd_dx", "bwd_dw"})


class CommandTest(unittest.TestCase):
    def test_a_profile_runs_the_confirmatory_command_with_a_shorter_budget_and_no_checkpoints(self):
        full = phases.confirmatory_command(TRACKS, TUNED, "tuned", "./metalpuffer", RUN)
        short = phases.profile_command(TRACKS, TUNED, "tuned", "./metalpuffer", RUN, rollouts=6)
        self.assertEqual(value_after(short, "--total-steps"), str(6 * 16384 * 256))
        self.assertNotIn("--save", short)
        self.assertNotIn("--save-every", short)
        strip = {"--total-steps", "--save", "--save-every"}
        def rest(cmd):
            out, skip = [], False
            for a in cmd:
                if skip:
                    skip = False
                    continue
                if a in strip:
                    skip = True
                    continue
                out.append(a)
            return out
        self.assertEqual(rest(short), rest(full))
        self.assertIn("--save", full)

    def test_each_arm_s_command_is_its_first_confirmatory_seed(self):
        cmd = phases.profile_command(TRACKS, TUNED, "track_a", "./metalpuffer", RUN, rollouts=50)
        self.assertEqual(value_after(cmd, "--seed"), str(TRACKS["seeds"]["confirmatory"][0]))
        self.assertEqual(value_after(cmd, "--hidden"), "32")
        self.assertEqual(value_after(cmd, "--total-steps"), str(50 * 4096 * 32))


class DriverTest(unittest.TestCase):
    def test_engine_options_are_mp_variables_only(self):
        from optimization import run_profile
        self.assertEqual(run_profile._extra_env(["MP_MPS_GEMM=1"]), {"MP_MPS_GEMM": "1"})
        for bad in (["PATH=/tmp"], ["MP_MPS_GEMM"]):
            with self.assertRaises(SystemExit):
                run_profile._extra_env(bad)

    def test_the_summary_gives_each_group_its_time_and_share_and_each_layer_product_its_rate(self):
        from optimization import run_profile
        parsed = phases.parse(OUTPUT)
        record = {"arm": "track_a", "profile": parsed, "groups_ms": phases.group(parsed["phases"]),
                  "layer_gemm_tflops": phases.layer_gemm_tflops(parsed)}
        text = run_profile.summary([record])
        self.assertIn("| layer_gemm | 7.04 (43.7%) |", text)
        self.assertIn("| other | 0.50 (3.1%) |", text)
        self.assertIn("| sum of phases | 16.09 |", text)
        self.assertIn("| fwd_gemm TFLOPS | 1.55 |", text)


if __name__ == "__main__":
    unittest.main()
