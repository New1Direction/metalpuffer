"""Tests for the Breakout battery driver's env-only throughput run (parity/run_breakout_parity.py).

Run from the repository root: python3 bench/cross-platform/tests/test_breakout_battery.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
HARNESS = XP / "build" / "breakout_parity_fma"
sys.path.insert(0, str(XP / "parity"))

import run_breakout_parity as bp  # noqa: E402


def speed_record(identical: bool) -> dict:
    spec = {"name": "speed_env_only", "expect": "speed"}
    result = {"replay_identical": identical, "median_transitions_per_s": 2.0e8, "median_frames_per_s": 6.0e8,
              "transitions_per_s": [1.9e8, 2.0e8, 2.1e8, 2.0e8, 1.8e8], "submission": "one block",
              "steps_per_block": 4096, "repeats": 5}
    verdict, reasons = bp.check_run(spec, result)
    return {**spec, "verdict": verdict, "reasons": reasons, "command": "harness", "result": result}


class SpeedRunTest(unittest.TestCase):
    def test_the_battery_measures_env_only_throughput_in_the_trainers_format(self) -> None:
        for backend, obs in (("metal", ["--obs", "fp16"]), ("cuda", [])):
            with self.subTest(backend=backend):
                speed = [r for r in bp.plan(backend, quick=False) if r["expect"] == "speed"]
                self.assertEqual(len(speed), 1)
                self.assertEqual(speed[0]["args"], ["--mode", "speed", "--envs", "4096", "--steps", "4096",
                                                    "--repeats", "5", *obs])

    def test_a_failed_replay_invalidates_the_figure(self) -> None:
        good, bad = speed_record(True), speed_record(False)
        self.assertEqual((good["verdict"], good["reasons"]), ("pass", []))
        self.assertEqual(bad["verdict"], "fail")
        self.assertIn("replay", bad["reasons"][0])
        self.assertTrue(bp.env_only([good])["valid"])
        self.assertFalse(bp.env_only([bad])["valid"])
        self.assertEqual(bp.env_only([good])["median_transitions_per_s"], 2.0e8)

    def test_a_battery_without_a_speed_run_has_no_env_only_figure(self) -> None:
        self.assertIsNone(bp.env_only([]))


def lockstep_record(name: str, expect: str, transitions: int, float_only: int) -> dict:
    steps = {"transitions": transitions, "exact": transitions - float_only, "float_only": float_only, "discrete": 0,
             "subnormal_inputs": 0}
    verdict = "pass" if expect == "exact" else "measured"
    return {"name": name, "expect": expect, "verdict": verdict, "reasons": [], "command": "harness",
            "result": {"steps": steps}}


class SummaryTest(unittest.TestCase):
    def test_only_runs_expected_to_match_exactly_count_as_matched_lockstep_transitions(self) -> None:
        records = [lockstep_record("lockstep_matched_random_fp16", "exact", 100, 0),
                   lockstep_record("lockstep_matched_mixed_fp32", "exact", 100, 0),
                   lockstep_record("lockstep_matched_strict_ref_mixed", "measure", 50, 5)]
        summary = bp.summarise(records, [])
        self.assertTrue(summary["matched_all_exact"])
        self.assertEqual(summary["matched_lockstep_transitions"], 200)


@unittest.skipUnless(sys.platform == "darwin" and HARNESS.exists(), "needs the Metal harness (make -C bench/cross-platform)")
class MetalSpeedModeTest(unittest.TestCase):
    """The Metal harness's speed mode: one command buffer per block, each dispatch on its own action slice."""

    def speed(self, *args: str) -> tuple[int, dict]:
        done = subprocess.run([str(HARNESS), "--mode", "speed", "--envs", "300", "--steps", "32", "--repeats", "3",
                               *args], cwd=REPO, capture_output=True, text=True, timeout=120)
        return done.returncode, json.loads(done.stdout)

    def test_the_command_buffer_runs_every_step_with_its_own_actions(self) -> None:
        for obs in ("fp16", "fp32"):
            with self.subTest(obs=obs):
                code, doc = self.speed("--obs", obs)
                self.assertEqual(code, 0)
                self.assertTrue(doc["result"]["replay_identical"])
                self.assertEqual(doc["result"]["replayed_steps"], 32 * 4)
                self.assertIn("command buffer", doc["result"]["submission"])

    def test_a_timed_path_that_does_different_work_fails_the_replay_check(self) -> None:
        code, doc = self.speed("--speed-self-test")
        self.assertEqual(code, 1)
        self.assertFalse(doc["result"]["replay_identical"])


if __name__ == "__main__":
    unittest.main()
