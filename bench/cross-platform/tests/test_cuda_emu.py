"""The CUDA parity harness, built on the host emulation of the CUDA runtime, must match the reference exactly.

The emulated "device" is the CPU running PufferLib's verbatim breakout.cu through its own host API (puf_vec_create,
puf_reset, puf_step). Both it and the reference are compiled without floating-point contraction and call the same
libm functions, so any difference would come from the harness itself: its device mirror, the state commits, the
episode drain or the field offsets. This tests the CUDA tooling where no NVIDIA GPU is available; it measures
nothing about a GPU. (With contraction on, clang's C and C++ front ends fuse a few collision expressions
differently, so only the strict build is compared; see the cuda-emu target in the Makefile.)

Run from anywhere: python3 bench/cross-platform/tests/test_cuda_emu.py (after make -C bench/cross-platform cuda-emu)
"""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
BUILDS = ("strict",)


def harness(build: str, *args: str) -> dict:
    binary = XP / "build" / f"breakout_parity_cuda_emu_{build}"
    done = subprocess.run([str(binary), *args], cwd=REPO, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def speed(*args: str) -> tuple[int, dict]:
    binary = XP / "build" / "breakout_parity_cuda_emu_strict"
    done = subprocess.run([str(binary), "--mode", "speed", "--envs", "64", "--steps", "16", "--repeats", "3", *args],
                          cwd=REPO, capture_output=True, text=True)
    return done.returncode, json.loads(done.stdout)


class CudaEmulationSpeedMode(unittest.TestCase):
    """The env-only throughput mode's mechanics: one CUDA graph per block, each launch on its own action slice."""

    def test_the_graph_runs_every_step_with_its_own_actions(self) -> None:
        code, doc = speed()
        result = doc["result"]
        self.assertEqual(code, 0)
        self.assertEqual(doc["policy"], "random")
        self.assertTrue(result["replay_identical"])
        self.assertEqual(result["replayed_steps"], 16 * (3 + 1))
        self.assertEqual(result["transitions_per_block"], 64 * 16)
        self.assertIn("CUDA graph", result["submission"])
        rates = sorted(result["transitions_per_s"])
        self.assertEqual(len(rates), 3)
        self.assertAlmostEqual(result["median_transitions_per_s"], rates[1], delta=0.1)
        self.assertAlmostEqual(result["median_frames_per_s"], 3 * result["median_transitions_per_s"], delta=0.5)
        self.assertEqual(len(result["block_seconds"]), 3)

    def test_a_timed_path_that_does_different_work_fails_the_replay_check(self) -> None:
        code, doc = speed("--speed-self-test")
        self.assertEqual(code, 1)
        self.assertFalse(doc["result"]["replay_identical"])
        self.assertTrue(doc["result"]["self_test"])


class CudaEmulationParity(unittest.TestCase):
    def test_reports_the_emulated_cuda_backend(self) -> None:
        doc = harness("strict", "--mode", "lockstep", "--envs", "8", "--steps", "1")
        self.assertEqual(doc["backend"], "cuda")
        self.assertIn("host emulation", doc["device"])
        self.assertEqual(doc["obs"], "bf16")

    def test_lockstep_transitions_are_exact(self) -> None:
        for build in BUILDS:
            for policy in ("mixed", "tracker"):
                with self.subTest(build=build, policy=policy):
                    result = harness(build, "--mode", "lockstep", "--envs", "512", "--steps", "256",
                                     "--policy", policy)["result"]
                    steps = result["steps"]
                    self.assertEqual(result["initial"]["exact"], result["initial"]["transitions"])
                    self.assertEqual(steps["transitions"], 512 * 256)
                    self.assertEqual(steps["exact"], steps["transitions"], steps["field_mismatch"])
                    self.assertGreater(steps["coverage"]["brick_hit"], 0)

    def test_edge_cases_are_exact(self) -> None:
        for build in BUILDS:
            result = harness(build, "--mode", "edge", "--envs", "512", "--edge-cases", "1024",
                             "--edge-steps", "3")["result"]
            kinds = {k: v for k, v in result.items() if isinstance(v, dict)}
            self.assertEqual(len(kinds), 6)
            for kind, tally in kinds.items():
                with self.subTest(build=build, kind=kind):
                    self.assertEqual(tally["transitions"], 1024 * 3)
                    self.assertEqual(tally["exact"], tally["transitions"], tally["field_mismatch"])

    def test_free_running_never_diverges(self) -> None:
        for build in BUILDS:
            with self.subTest(build=build):
                result = harness(build, "--mode", "free", "--envs", "512", "--steps", "1024",
                                 "--policy", "random")["result"]
                self.assertEqual(result["envs_never_diverged"], 512)
                self.assertGreater(result["reference_episodes"], 0)
                self.assertEqual(result["impl_episodes"], result["reference_episodes"])
                self.assertEqual(result["impl_mean_score"], result["reference_mean_score"])
                self.assertEqual(result["impl_mean_frames"], result["reference_mean_frames"])

    def test_trig_substitution_runs_through_the_device_kernel(self) -> None:
        # The emulated sinf is the host's, so substituting it must change nothing and miss no argument.
        result = harness("strict", "--mode", "lockstep", "--envs", "512", "--steps", "128", "--policy", "mixed",
                         "--trig-sub")["result"]
        self.assertGreater(result["trig_arguments"], 0)
        self.assertEqual(result["trig_override_misses"], 0)
        self.assertEqual(result["steps"]["exact"], result["steps"]["transitions"])


if __name__ == "__main__":
    unittest.main()
