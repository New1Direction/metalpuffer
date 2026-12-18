"""The Admiral CUDA parity harness, built on the host emulation of the CUDA runtime, must match the reference exactly.

The emulated "device" is the CPU running PufferLib's verbatim admiral.cu through its own host API (puf_vec_create,
puf_reset, puf_step), with the curriculum kernel and the shared d_curriculum. Both it and the reference are compiled
without floating-point contraction and call the same libm functions, so any difference would come from the harness:
its buffers, the state, log and curriculum commits, the math kernel or the field offsets. This tests the CUDA tooling
where no NVIDIA GPU is available; it measures nothing about a GPU. Every run is judged by the battery driver's own
checks (parity/run_admiral_parity.py).

Run from anywhere: python3 bench/cross-platform/tests/test_admiral_cuda_emu.py
(after make -C bench/cross-platform admiral-cuda-emu)
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
sys.path.insert(0, str(XP / "parity"))

import run_admiral_parity as rap  # noqa: E402

HARNESS = XP / "build" / "admiral_parity_cuda_emu_strict"


def harness(*args: str) -> tuple[int, dict]:
    """0 is a finished run (speed mode: replay identical), 1 a failed replay check; anything else is an error."""
    done = subprocess.run([str(HARNESS), *args], cwd=REPO, capture_output=True, text=True, timeout=300)
    if done.returncode not in (0, 1):
        raise AssertionError(f"harness error ({done.returncode}): {done.stderr.strip()}")
    return done.returncode, json.loads(done.stdout)


@unittest.skipUnless(HARNESS.exists(), "make -C bench/cross-platform admiral-cuda-emu")
class CudaEmulationParity(unittest.TestCase):
    def assert_verdict(self, code: int, doc: dict, expect: str) -> None:
        verdict, reasons = rap.check({"expect": expect}, code, doc)
        self.assertEqual(verdict, "pass", reasons)

    def test_reports_the_emulated_cuda_backend(self) -> None:
        _, doc = harness("--mode", "lockstep", "--agents", "8", "--steps", "1")
        self.assertEqual(doc["backend"], "cuda")
        self.assertIn("host emulation", doc["device"])
        self.assertEqual(doc["games"], 4)

    def test_lockstep_is_exact_natural_and_matched(self) -> None:
        for policy in rap.POLICIES:
            for matched in ((), ("--math-sub",)):
                with self.subTest(policy=policy, matched=bool(matched)):
                    code, doc = harness("--mode", "lockstep", "--agents", "1024", "--steps", "128", "--policy", policy,
                                        *matched)
                    self.assert_verdict(code, doc, "exact")
                    self.assertEqual(doc["result"]["steps"]["transitions"], 512 * 128)

    def test_ships_meet_the_wall_rule_in_the_edges_scenario(self) -> None:
        code, doc = harness("--mode", "lockstep", "--agents", "1024", "--steps", "64", "--policy", "purposeful",
                            "--scenario", "edges")
        self.assert_verdict(code, doc, "exact")
        self.assertGreater(doc["result"]["coverage"]["wall_hit"], 1000)

    def test_the_last_levels_are_exact_in_lockstep_and_free(self) -> None:
        for level in rap.LAST_LEVELS:
            with self.subTest(level=level, mode="lockstep"):
                code, doc = harness("--mode", "lockstep", "--agents", "1024", "--steps", "64", "--policy", "purposeful",
                                    "--mastered-level", str(level))
                self.assert_verdict(code, doc, "exact")
                self.assertEqual(doc["result"]["mastered_level_start"], level)
                self.assertGreater(doc["result"]["coverage"]["level_change"], 0)
            with self.subTest(level=level, mode="free"):
                code, doc = harness("--mode", "free", "--agents", "1024", "--steps", "64", "--policy", "purposeful",
                                    "--mastered-level", str(level))
                self.assert_verdict(code, doc, "never_diverge")
                self.assertEqual(doc["result"]["curriculum"]["mastered_level_start_reference"], level)

    def test_a_mastered_level_above_the_last_is_refused(self) -> None:
        done = subprocess.run([str(HARNESS), "--mode", "lockstep", "--agents", "8", "--steps", "1",
                               "--mastered-level", "21"], cwd=REPO, capture_output=True, text=True, timeout=60)
        self.assertNotIn(done.returncode, (0, 1))
        self.assertIn("--mastered-level", done.stderr)

    def test_free_running_never_diverges(self) -> None:
        for policy in rap.POLICIES:
            with self.subTest(policy=policy):
                code, doc = harness("--mode", "free", "--agents", "512", "--steps", "256", "--policy", policy)
                self.assert_verdict(code, doc, "never_diverge")
                self.assertGreater(doc["result"]["reference_episodes"]["episodes"], 0)

    def test_math_substitution_runs_through_the_device_kernel(self) -> None:
        # The emulated device's libm is the host's, so substituting its values must change nothing and miss nothing.
        code, doc = harness("--mode", "lockstep", "--agents", "1024", "--steps", "64", "--policy", "purposeful",
                            "--math-sub")
        self.assert_verdict(code, doc, "exact")
        math = doc["result"]["math"]
        self.assertGreater(math["device_values"], 0)
        self.assertEqual(math["override_misses"], 0)
        for fn, counts in math["device_vs_host"].items():
            with self.subTest(fn=fn):
                self.assertGreater(counts["calls"], 0)
                self.assertEqual(counts["differ"], 0)

    def test_the_self_test_is_reported_as_the_first_divergence(self) -> None:
        for mode in ("lockstep", "free"):
            with self.subTest(mode=mode):
                code, doc = harness("--mode", mode, "--agents", "64", "--steps", "4", "--self-test")
                self.assert_verdict(code, doc, "detects")


@unittest.skipUnless(HARNESS.exists(), "make -C bench/cross-platform admiral-cuda-emu")
class CudaEmulationSpeedMode(unittest.TestCase):
    """The env-only throughput mode's mechanics: one CUDA graph per block, each step on its own action slice."""

    def test_the_graph_runs_every_step_with_its_own_actions(self) -> None:
        code, doc = harness("--mode", "speed", "--agents", "256", "--steps", "16", "--repeats", "3")
        result = doc["result"]
        self.assertEqual(code, 0)
        self.assertEqual(doc["policy"], "random")
        self.assertTrue(result["replay_identical"])
        self.assertEqual(result["replayed_steps"], 16 * (3 + 1))
        self.assertEqual(result["agent_steps_per_block"], 256 * 16)
        self.assertIn("CUDA graph", result["submission"])
        rates = sorted(result["agent_steps_per_s"])
        self.assertEqual(len(rates), 3)
        self.assertAlmostEqual(result["median_agent_steps_per_s"], rates[1], delta=0.1)
        self.assertAlmostEqual(result["median_game_steps_per_s"], result["median_agent_steps_per_s"] / 2, delta=0.5)

    def test_a_timed_path_that_does_different_work_fails_the_replay_check(self) -> None:
        code, doc = harness("--mode", "speed", "--agents", "256", "--steps", "16", "--repeats", "1",
                            "--speed-self-test")
        self.assertEqual(code, 1)
        self.assertFalse(doc["result"]["replay_identical"])
        self.assertTrue(doc["result"]["self_test"])
        self.assertEqual(rap.check({"expect": "replay_fails"}, code, doc)[0], "pass")


if __name__ == "__main__":
    unittest.main()
