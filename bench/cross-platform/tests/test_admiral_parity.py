"""The Metal port of admiral.cu on this Mac's GPU, against the reference: needs the GPU.

parity/admiral_parity.mm compiles examples/puffer_admiral.metal with safe math and precise functions and dispatches
its kernels as admiral.cu's puf_step launches them. With the reference given the GPU's math values and flushing
subnormals to zero (matched), every transition must be bit-identical; the speed mode's replay check must pass, and
fail when the timed path skips action slices. Every run is judged by the battery driver's own checks
(parity/run_admiral_parity.py). The full battery, with natural runs and episode statistics, is that driver.

Skipped off macOS, before make -C bench/cross-platform admiral-metal, and when XP_SKIP_GPU_TESTS is set (for a Mac
whose GPU is busy with timed runs). Run from anywhere: python3 bench/cross-platform/tests/test_admiral_parity.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
sys.path.insert(0, str(XP / "parity"))

import run_admiral_parity as rap  # noqa: E402

HARNESS = XP / "build" / "admiral_parity_strict"
MATCHED = tuple(rap.BACKENDS["metal"]["matched"])
RUNNABLE = sys.platform == "darwin" and HARNESS.exists() and not os.environ.get("XP_SKIP_GPU_TESTS")
WHY_NOT = "needs macOS, make -C bench/cross-platform admiral-metal, and XP_SKIP_GPU_TESTS unset"


def harness(*args: str) -> tuple[int, dict]:
    """0 is a finished run (speed mode: replay identical), 1 a failed replay check; anything else is an error."""
    done = subprocess.run([str(HARNESS), *args], cwd=REPO, capture_output=True, text=True, timeout=600)
    if done.returncode not in (0, 1):
        raise AssertionError(f"harness error ({done.returncode}): {done.stderr.strip()}")
    return done.returncode, json.loads(done.stdout)


@unittest.skipUnless(RUNNABLE, WHY_NOT)
class MetalAdmiralParity(unittest.TestCase):
    def assert_verdict(self, code: int, doc: dict, expect: str) -> None:
        verdict, reasons = rap.check({"expect": expect}, code, doc)
        self.assertEqual(verdict, "pass", reasons)

    def test_reports_the_metal_backend(self) -> None:
        _, doc = harness("--mode", "lockstep", "--agents", "8", "--steps", "1")
        self.assertEqual(doc["backend"], "metal")
        self.assertEqual(doc["games"], 4)

    def test_matched_lockstep_is_exact_for_every_policy(self) -> None:
        for policy in rap.POLICIES:
            with self.subTest(policy=policy):
                code, doc = harness("--mode", "lockstep", "--agents", "1024", "--steps", "64", "--policy", policy,
                                    *MATCHED)
                self.assert_verdict(code, doc, "exact")
                self.assertGreater(doc["result"]["math"]["device_values"], 0)

    def test_ships_meet_the_wall_rule_in_the_edges_scenario(self) -> None:
        code, doc = harness("--mode", "lockstep", "--agents", "1024", "--steps", "64", "--policy", "random",
                            "--scenario", "edges", *MATCHED)
        self.assert_verdict(code, doc, "exact")
        self.assertGreater(doc["result"]["coverage"]["wall_hit"], 1000)

    def test_matched_free_runs_never_diverge(self) -> None:
        code, doc = harness("--mode", "free", "--agents", "512", "--steps", "128", "--policy", "purposeful", *MATCHED)
        self.assert_verdict(code, doc, "never_diverge")
        self.assertGreater(doc["result"]["reference_episodes"]["episodes"], 0)

    def test_the_self_test_is_reported_as_the_first_divergence(self) -> None:
        for mode in ("lockstep", "free"):
            with self.subTest(mode=mode):
                code, doc = harness("--mode", mode, "--agents", "64", "--steps", "4", *MATCHED, "--self-test")
                self.assert_verdict(code, doc, "detects")


@unittest.skipUnless(RUNNABLE, WHY_NOT)
class MetalAdmiralSpeedMode(unittest.TestCase):
    """The speed mode's mechanics: one command buffer per block, each step on its own action slice. The tests check
    the replay, not the rate."""

    def test_the_command_buffer_runs_every_step_with_its_own_actions(self) -> None:
        code, doc = harness("--mode", "speed", "--agents", "512", "--steps", "32", "--repeats", "3")
        self.assertEqual(code, 0)
        self.assertTrue(doc["result"]["replay_identical"])
        self.assertEqual(doc["result"]["replayed_steps"], 32 * 4)
        self.assertIn("command buffer", doc["result"]["submission"])

    def test_a_timed_path_that_does_different_work_fails_the_replay_check(self) -> None:
        code, doc = harness("--mode", "speed", "--agents", "512", "--steps", "32", "--repeats", "1",
                            "--speed-self-test")
        self.assertEqual(code, 1)
        self.assertFalse(doc["result"]["replay_identical"])
        self.assertEqual(rap.check({"expect": "replay_fails"}, code, doc)[0], "pass")


if __name__ == "__main__":
    unittest.main()
