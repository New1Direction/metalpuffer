"""Parity of examples/puffer_squared.metal with PufferLib's squared.h, through the Metal harness.

The harness (parity/squared_parity.mm) runs the plugin as MetalPuffer compiles and dispatches it next to the portable
reference (reference/squared_ref.c: the vendored squared.h compiled verbatim, with glibc's rand_r) and compares every
transition exactly. These tests run it in each mode and check its report. They then run it on mutated copies of the
plugin, each with one plausible porting bug, and require the harness to report each one, so a passing run cannot
come from a comparison that checks nothing. macOS only (Metal).

Run from anywhere, after make -C bench/cross-platform squared:
    python3 bench/cross-platform/tests/test_squared_parity.py
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, ClassVar

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
HARNESS = XP / "build" / "squared_parity"
PLUGIN = REPO / "examples" / "puffer_squared.metal"

POLICIES = ("random", "sticky", "seeker")
FIELDS = ("r", "c", "tick", "rng", "target", "obs", "obs_padding", "reward", "terminal")
FULL_ENVS = 4096
FULL_STEPS = 256  # 1,048,576 transitions per policy and mode
SMALL = ("--envs", "512", "--steps", "64")
RUN_TIMEOUT_S = 120

# Every agent cell x every other target cell x ticks 0-33 x 5 actions. Of these, by hand:
#   timeouts: every case at tick 33, 121 * 120 * 5 = 72,600
#   off the grid, ticks 0-32: 11 edge cells per direction, 44 (cell, move) pairs, x 120 targets x 33 = 174,240
#   target, ticks 0-32: 121 * 4 - 44 = 440 moves stay on the grid, one target cell each, x 33 ticks = 14,520
EXHAUSTIVE_CASES = 121 * 120 * 34 * 5
EXHAUSTIVE_KINDS = {"timeout": 72_600, "out_of_bounds": 174_240, "target": 14_520}

Report = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class Run:
    code: int
    report: Report

    @property
    def result(self) -> Report:
        result: Report = self.report["result"]
        return result


def harness(*args: str) -> Run:
    """Run the harness from the repository root; 0 is exact, 1 is a mismatch, anything else a setup error."""
    done = subprocess.run([str(HARNESS), *args], cwd=REPO, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    if done.returncode not in (0, 1):
        raise AssertionError(f"harness setup error ({done.returncode}): {done.stderr.strip()}")
    return Run(done.returncode, json.loads(done.stdout))


@unittest.skipUnless(sys.platform == "darwin", "the plugin runs on Metal")
class ExactParity(unittest.TestCase):
    runs: ClassVar[dict[tuple[str, str], Run]] = {}

    @classmethod
    def setUpClass(cls) -> None:
        size = ("--envs", str(FULL_ENVS), "--steps", str(FULL_STEPS))
        cls.runs = {
            (mode, policy): harness("--mode", mode, "--policy", policy, *size)
            for mode in ("lockstep", "free")
            for policy in POLICIES
        }

    def assert_exact(self, run: Run) -> Report:
        result = run.result
        self.assertEqual(run.code, 0, result["mismatch_by_field"])
        self.assertTrue(run.report["ok"])
        self.assertEqual(result["exact_transitions"], result["transitions"])
        self.assertEqual(result["mismatch_by_field"], dict.fromkeys(FIELDS, 0))
        self.assertEqual(result["reference_invariant_violations"], 0)
        episodes = result["episodes"]
        self.assertGreater(episodes["reference"], 0)
        self.assertEqual(episodes["plugin"], episodes["reference"])
        for key in ("mean_return", "mean_length", "mean_perf"):
            self.assertEqual(result[key]["plugin"], result[key]["reference"], key)
        kinds = result["terminal_kinds"]
        self.assertEqual(kinds["plugin"], kinds["reference"])
        for side in ("reference", "plugin"):
            for anomaly in ("unexplained", "missed", "reward_inconsistent"):
                self.assertEqual(kinds[side][anomaly], 0, f"{side} {anomaly}")
        return result

    def test_lockstep_is_exact_for_every_policy(self) -> None:
        for policy in POLICIES:
            with self.subTest(policy=policy):
                run = self.runs[("lockstep", policy)]
                result = self.assert_exact(run)
                self.assertEqual(run.report["obs"], "fp16")
                self.assertEqual(result["transitions"], FULL_ENVS * FULL_STEPS)
                self.assertEqual(result["initial"]["exact"], FULL_ENVS)
                self.assertEqual(result["resyncs"], 0)
                self.assertEqual(result["obs_values_compared"], FULL_ENVS * FULL_STEPS * 121)
                self.assertEqual(result["obs_values_differing"], 0)
                self.assertEqual(result["episode_records_unmatched"], 0)

    def test_free_running_never_diverges(self) -> None:
        for policy in POLICIES:
            with self.subTest(policy=policy):
                result = self.assert_exact(self.runs[("free", policy)])
                self.assertEqual(result["transitions"], FULL_ENVS * FULL_STEPS)
                self.assertEqual(result["envs_never_diverged"], FULL_ENVS)
                self.assertIsNone(result["first_divergence_step"])
                self.assertEqual(result["first_divergences"], [])
                self.assertEqual(result["episode_steps_differing"], 0)

    def test_policies_reach_every_kind_of_terminal(self) -> None:
        kinds = {p: self.runs[("lockstep", p)].result["terminal_kinds"]["reference"] for p in POLICIES}
        for policy in ("random", "sticky"):
            for kind in ("target", "timeout", "out_of_bounds"):
                self.assertGreater(kinds[policy][kind], 0, f"{policy} {kind}")
        seeker = self.runs[("lockstep", "seeker")].result
        self.assertGreater(seeker["mean_perf"]["reference"], 0.95)  # the seeker reaches most targets
        self.assertGreater(kinds["seeker"]["out_of_bounds"], 0)

    def test_exhaustive_transitions_are_exact(self) -> None:
        for obs in ("fp16", "fp32"):
            with self.subTest(obs=obs):
                result = self.assert_exact(harness("--mode", "exhaustive", "--obs", obs))
                self.assertEqual(result["transitions"], EXHAUSTIVE_CASES)
                kinds = result["terminal_kinds"]["reference"]
                self.assertEqual({k: kinds[k] for k in EXHAUSTIVE_KINDS}, EXHAUSTIVE_KINDS)

    def test_fp32_observations(self) -> None:
        for policy in POLICIES:
            with self.subTest(policy=policy):
                run = harness("--mode", "lockstep", "--policy", policy, "--obs", "fp32", *SMALL)
                self.assertEqual(run.report["obs_stride"], 121)
                self.assert_exact(run)

    def test_a_partial_threadgroup(self) -> None:
        # 1000 envs: the trainer's dispatch rounds up to 4 groups of 256, and the 24 spare threads must do nothing.
        run = harness("--mode", "lockstep", "--policy", "seeker", "--envs", "1000", "--steps", "64")
        self.assertEqual(self.assert_exact(run)["transitions"], 64_000)


@dataclasses.dataclass(frozen=True)
class Mutant:
    name: str
    edits: tuple[tuple[str, str], ...]  # each old text must occur exactly once in the plugin
    args: tuple[str, ...]
    signal: str  # a field of mismatch_by_field, "initial" or "episodes"


MUTANTS = (
    Mutant("down_and_up_swapped", (("#define PSQ_DOWN 1\n", "#define PSQ_DOWN 2\n"),
                                   ("#define PSQ_UP 2\n", "#define PSQ_UP 1\n")),
           ("--mode", "lockstep", *SMALL), "r"),
    Mutant("right_edge_one_cell_late", (("s.c >= PSQ_SIZE", "s.c > PSQ_SIZE"),),
           ("--mode", "lockstep", "--policy", "sticky", *SMALL), "terminal"),
    Mutant("timeout_one_tick_early", (("s.tick > PSQ_MAX_TICK", "s.tick >= PSQ_MAX_TICK"),),
           ("--mode", "lockstep", *SMALL), "terminal"),
    # Only a step onto the target on tick 34 tells these apart, which the exhaustive set contains.
    Mutant("target_beats_timeout", (("if (s.tick > PSQ_MAX_TICK || ",
                                     "if ((s.tick > PSQ_MAX_TICK && s.r * PSQ_SIZE + s.c != s.target) || "),),
           ("--mode", "exhaustive"), "reward"),
    Mutant("generator_seeded_with_index_plus_one", (("s.rng = tid;", "s.rng = tid + 1u;"),),
           ("--mode", "lockstep", *SMALL), "initial"),
    Mutant("generator_takes_10_high_bits", (("(next / 65536u) % 2048u", "(next / 65536u) % 1024u"),),
           ("--mode", "lockstep", *SMALL), "initial"),
    # Env 49's first draw is the centre cell (tests/test_squared_ref.c), so 512 envs include a redraw.
    Mutant("centre_not_redrawn", (("} while (target_idx == PSQ_CENTER);", "} while (false);"),),
           ("--mode", "lockstep", *SMALL), "initial"),
    Mutant("target_drawn_as_agent", (("cell = PSQ_TARGET;", "cell = PSQ_AGENT;"),),
           ("--mode", "lockstep", *SMALL), "obs"),
    Mutant("padding_left_unwritten", (("    mp_zero_obs_pad(obs, tid, p);\n", ""),),
           ("--mode", "lockstep", *SMALL), "obs_padding"),
    Mutant("episode_length_one_short", (("reward, (float)s.tick, perf", "reward, (float)(s.tick - 1), perf"),),
           ("--mode", "lockstep", *SMALL), "episodes"),
    Mutant("metrics_swapped", (("perf, reward, 0.0f, 0.0f);", "reward, perf, 0.0f, 0.0f);"),),
           ("--mode", "lockstep", *SMALL), "episodes"),
)


def mutate(source: str, mutant: Mutant) -> str:
    for old, new in mutant.edits:
        count = source.count(old)
        if count != 1:
            raise AssertionError(f"{mutant.name}: {old!r} occurs {count} times in the plugin")
        source = source.replace(old, new)
    return source


@unittest.skipUnless(sys.platform == "darwin", "the plugin runs on Metal")
class MutantsAreCaught(unittest.TestCase):
    def run_mutant(self, mutant: Mutant, workdir: Path) -> Run:
        path = workdir / f"{mutant.name}.metal"
        path.write_text(mutate(PLUGIN.read_text(), mutant))
        return harness("--plugin", str(path), *mutant.args)

    def test_every_mutant_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for mutant in MUTANTS:
                with self.subTest(mutant=mutant.name):
                    run = self.run_mutant(mutant, Path(tmp))
                    self.assertEqual(run.code, 1)
                    self.assertFalse(run.report["ok"])
                    result = run.result
                    if mutant.signal == "initial":
                        self.assertLess(result["initial"]["exact"], result["initial"]["envs"])
                    elif mutant.signal == "episodes":
                        self.assertGreater(result["episode_records_unmatched"], 0)
                    else:
                        self.assertGreater(result["mismatch_by_field"][mutant.signal], 0)

    def test_free_mode_reports_the_first_divergence_of_each_env(self) -> None:
        mutant = dataclasses.replace(MUTANTS[0], args=("--mode", "free", "--policy", "seeker", *SMALL))
        with tempfile.TemporaryDirectory() as tmp:
            run = self.run_mutant(mutant, Path(tmp))
        result = run.result
        self.assertEqual(run.code, 1)
        self.assertGreater(result["envs_diverged"], 0)
        self.assertEqual(result["envs_never_diverged"] + result["envs_diverged"], 512)
        self.assertEqual(result["first_divergence_step"]["min"], 0)  # the first down or up move
        first = result["first_divergences"][0]
        self.assertIn("r", first["fields"])
        self.assertLess(result["exact_transitions"], result["transitions"])

    def test_the_unmodified_plugin_passes_the_same_runs(self) -> None:
        for args in {m.args for m in MUTANTS}:
            with self.subTest(args=args):
                run = harness("--plugin", str(PLUGIN), *args)
                self.assertEqual(run.code, 0)
                self.assertTrue(run.report["ok"])


if __name__ == "__main__":
    unittest.main()
