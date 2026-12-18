"""Tests for the Breakout battery driver (parity/run_breakout_parity.py): its env-only throughput run, and the CUDA
gate of BENCHMARK_PLAN.md amendment 8.

Run from the repository root: python3 bench/cross-platform/tests/test_breakout_battery.py
"""

from __future__ import annotations

import hashlib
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


# Amendment 8: on CUDA the runs that must be bit-exact or never diverge run unfused on both sides.
CUDA_LOGIC_RUNS = sorted([f"lockstep_matched_unfused_{p}" for p in bp.POLICIES]
                         + ["edge_matched_unfused_3step", "edge_matched_unfused_16step"]
                         + [f"free_matched_unfused_{p}" for p in bp.POLICIES])
CUDA_FUSED_NO_DISCRETE = [f"lockstep_matched_{p}" for p in bp.POLICIES] + ["edge_matched_3step", "edge_matched_16step"]
# The plans of the other backends as they were before amendment 8 (sha256 of the canonical JSON): it changes none.
UNCHANGED_PLANS = {
    ("metal", False): "f0f2ce310f36b511d380b4d52791b3d0929e13a55a79cf3937e7984b4633f086",
    ("metal", True): "ddb66595925fd2fe3508fa36d019a3568428ecff4ca09545cee1f3293cfa8880",
    ("cuda-emu", False): "3b2230a11ce91793a94edf9536891c3945f49fec91182a17d222fbdf9a6099ab",
    ("cuda-emu", True): "da9d0a75a3d65354c8e7228cad7b64d8483390286ff3eb646eb948b4b822d4c4",
}


def tally(transitions: int, float_only: int = 0, discrete: int = 0) -> dict:
    return {"transitions": transitions, "exact": transitions - float_only - discrete, "float_only": float_only,
            "discrete": discrete}


def checked_record(name: str, expect: str, result: dict) -> dict:
    spec = {"name": name, "expect": expect}
    verdict, reasons = bp.check_run(spec, result)
    return {**spec, "verdict": verdict, "reasons": reasons, "command": "harness", "result": result}


def free_result(envs: int, steps: int, never_diverged: int) -> dict:
    return {"envs": envs, "steps": steps, "envs_never_diverged": never_diverged, "reference_episodes": 7,
            "impl_episodes": 7}


class Amendment8PlanTest(unittest.TestCase):
    def test_the_cuda_logic_gate_runs_unfused_with_the_matched_inputs(self) -> None:
        for quick in (False, True):
            with self.subTest(quick=quick):
                gated = [r for r in bp.plan("cuda", quick) if r["expect"] in ("exact", "never_diverge")]
                self.assertEqual(sorted(r["name"] for r in gated), CUDA_LOGIC_RUNS)
                for r in gated:
                    self.assertEqual(r["build"], "unfused", r["name"])
                    self.assertIn("--trig-sub", r["args"], r["name"])

    def test_each_unfused_run_repeats_a_fused_run_with_only_the_build_changed(self) -> None:
        runs = {r["name"]: r for r in bp.plan("cuda", quick=False)}
        for name in CUDA_LOGIC_RUNS:
            self.assertEqual(runs[name]["args"], runs[name.replace("_unfused", "")]["args"], name)

    def test_the_fused_matched_runs_gate_only_discrete_mismatches(self) -> None:
        runs = {r["name"]: r for r in bp.plan("cuda", quick=False)}
        for name in CUDA_FUSED_NO_DISCRETE:
            self.assertEqual((runs[name]["build"], runs[name]["expect"]), ("fma", "no_discrete"), name)
        for p in bp.POLICIES:
            run = runs[f"free_matched_{p}"]
            self.assertEqual((run["build"], run["expect"]), ("fma", "measure"), p)

    def test_the_other_backends_plans_are_unchanged(self) -> None:
        for (backend, quick), digest in UNCHANGED_PLANS.items():
            with self.subTest(backend=backend, quick=quick):
                text = json.dumps(bp.plan(backend, quick), sort_keys=True)
                self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), digest)


class NoDiscreteCheckTest(unittest.TestCase):
    """Section 3's second condition, on the build PufferLib trains with: float-only differences are allowed."""

    def check(self, result: dict, name: str = "lockstep_matched_tracker") -> tuple[str, list[str]]:
        return bp.check_run({"name": name, "expect": "no_discrete"}, result)

    def test_float_only_differences_pass(self) -> None:
        result = {"initial": tally(4096), "steps": tally(8388608, float_only=118), "trig_override_misses": 0}
        self.assertEqual(self.check(result), ("pass", []))

    def test_a_discrete_mismatch_fails(self) -> None:
        verdict, reasons = self.check({"initial": tally(4096), "steps": tally(100, float_only=3, discrete=1)})
        self.assertEqual(verdict, "fail")
        self.assertEqual(len(reasons), 1)
        self.assertIn("1 of 100 transitions", reasons[0])

    def test_initial_states_that_differ_discretely_fail(self) -> None:
        verdict, reasons = self.check({"initial": tally(4096, discrete=2), "steps": tally(100)})
        self.assertEqual(verdict, "fail")
        self.assertIn("initial", reasons[0])

    def test_edge_runs_check_every_kind_of_state(self) -> None:
        result = {"walls": tally(24576, float_only=110), "paddle": tally(24576, discrete=1),
                  "trig_substituted": True, "trig_override_misses": 0}
        verdict, reasons = self.check(result, name="edge_matched_3step")
        self.assertEqual(verdict, "fail")
        self.assertEqual(len(reasons), 1)

    def test_a_missed_sin_cos_override_fails(self) -> None:
        verdict, reasons = self.check({"initial": tally(4096), "steps": tally(100), "trig_override_misses": 2})
        self.assertEqual(verdict, "fail")
        self.assertIn("2 sin/cos calls", reasons[0])


class Amendment8SummaryTest(unittest.TestCase):
    def test_a_fused_run_with_a_discrete_mismatch_is_summarised_apart_from_the_exact_runs(self) -> None:
        records = [checked_record("lockstep_matched_unfused_tracker", "exact",
                                  {"initial": tally(4096), "steps": tally(100)}),
                   checked_record("lockstep_matched_tracker", "no_discrete",
                                  {"initial": tally(4096), "steps": tally(100, float_only=3, discrete=1)})]
        summary = bp.summarise(records, [])
        self.assertTrue(summary["matched_all_exact"])
        self.assertFalse(summary["matched_no_discrete"])
        self.assertEqual(summary["matched_lockstep_transitions"], 100)

    def test_float_only_fused_differences_keep_the_summary_clean(self) -> None:
        records = [checked_record("lockstep_matched_tracker", "no_discrete",
                                  {"initial": tally(4096), "steps": tally(100, float_only=3)})]
        self.assertTrue(bp.summarise(records, [])["matched_no_discrete"])

    def test_only_free_runs_that_must_never_diverge_count_as_matched_free_transitions(self) -> None:
        records = [checked_record("free_matched_unfused_tracker", "never_diverge", free_result(4, 10, 4)),
                   checked_record("free_matched_tracker", "measure", free_result(4, 10, 1))]
        summary = bp.summarise(records, [])
        self.assertEqual(summary["matched_free_transitions"], 40)
        self.assertTrue(summary["matched_all_exact"])


if __name__ == "__main__":
    unittest.main()
