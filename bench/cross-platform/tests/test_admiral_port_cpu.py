"""The Metal port of admiral.cu, compiled as C++ and run on the CPU, against the reference.

parity/admiral_metal_cpu.cpp drives the kernels of examples/puffer_admiral.metal as the Metal harness does, on the
same buffers and in the same order, but on the CPU, where the port's arithmetic is the host's: no Metal compiler,
math library or GPU is involved. So matched runs, which give the reference the port's own math values, must be
exact; natural runs may differ only where the port has its own function (hypotf, which only observations use).
Every run is judged by the battery driver's own checks (parity/run_admiral_parity.py).

The tests then compile mutated copies of the port, each with one plausible porting bug, and require the harness to
report each one; and they run the harness built with its divergence check disabled, whose self-test then fails
(the mutation check: the checks here cannot pass with a comparison that checks nothing).

CPU only. Run from anywhere after make -C bench/cross-platform admiral-port-cpu:
    python3 bench/cross-platform/tests/test_admiral_port_cpu.py
"""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
sys.path.insert(0, str(XP / "parity"))

import run_admiral_parity as rap  # noqa: E402

BUILD = XP / "build"
HARNESS = BUILD / "admiral_parity_metal_cpu"
FAST = BUILD / "admiral_parity_metal_cpu_fast"
MUTANT_HARNESS = BUILD / "admiral_parity_metal_cpu_mutant"
REFERENCE = BUILD / "admiral_ref_strict.o"
CXX = os.environ.get("CXX") or "c++"
# As mk/admiral.mk compiles the port for the CPU (ADM_PORT_CPU_FLAGS) and the harness (ADM_CXXFLAGS).
PORT_FLAGS = ["-std=c++17", "-O2", "-Wno-attributes", "-fno-strict-aliasing", "-Iparity", "-Ireference"]
HARNESS_FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", '-DREF_MODE="strict"', "-Iparity", "-Ireference"]
FMA_ARCH = ["-mfma"] if platform.machine() == "x86_64" else []
SMALL = ("--agents", "1024", "--steps", "64")


@dataclasses.dataclass(frozen=True)
class Run:
    code: int
    doc: dict

    @property
    def result(self) -> dict:
        return self.doc["result"]


def harness(binary: Path, *args: str) -> Run:
    """0 is a finished run (speed mode: replay identical), 1 a failed replay check; anything else is an error."""
    done = subprocess.run([str(binary), *args], cwd=REPO, capture_output=True, text=True, timeout=300)
    if done.returncode not in (0, 1):
        raise AssertionError(f"harness error ({done.returncode}): {done.stderr.strip()}")
    return Run(done.returncode, json.loads(done.stdout))


def verdict(run: Run, expect: str) -> tuple[str, list[str]]:
    return rap.check({"expect": expect}, run.code, run.doc)


@unittest.skipUnless(HARNESS.exists(), "make -C bench/cross-platform admiral-port-cpu")
class PortOnTheCpu(unittest.TestCase):
    def assert_verdict(self, run: Run, expect: str) -> None:
        got, reasons = verdict(run, expect)
        self.assertEqual(got, "pass", reasons)

    def test_matched_lockstep_is_exact_for_every_policy(self) -> None:
        for policy in rap.POLICIES:
            with self.subTest(policy=policy):
                run = harness(HARNESS, "--mode", "lockstep", *SMALL, "--policy", policy, "--math-sub")
                self.assert_verdict(run, "exact")
                self.assertGreater(run.result["math"]["device_values"], 0)

    def test_matched_free_runs_never_diverge(self) -> None:
        for policy in rap.POLICIES:
            with self.subTest(policy=policy):
                run = harness(HARNESS, "--mode", "free", "--agents", "512", "--steps", "128", "--policy", policy,
                              "--math-sub")
                self.assert_verdict(run, "never_diverge")
                self.assertGreater(run.result["reference_episodes"]["episodes"], 0)

    def test_natural_runs_differ_only_in_observations(self) -> None:
        for policy in rap.POLICIES:
            with self.subTest(policy=policy):
                run = harness(HARNESS, "--mode", "lockstep", *SMALL, "--policy", policy)
                self.assert_verdict(run, "trajectory_exact")
                groups = set(run.result["steps"]["groups"]) | set(run.result["initial"]["games"]["groups"])
                self.assertTrue(all(g.startswith("obs.") for g in groups), groups)

    def test_ships_meet_the_wall_rule_in_the_edges_scenario(self) -> None:
        run = harness(HARNESS, "--mode", "lockstep", *SMALL, "--policy", "random", "--math-sub", "--scenario", "edges")
        self.assert_verdict(run, "exact")
        self.assertGreater(run.result["coverage"]["wall_hit"], 1000)

    def test_purposeful_play_moves_the_curriculum_and_stays_exact(self) -> None:
        run = harness(HARNESS, "--mode", "lockstep", "--agents", "1024", "--steps", "128", "--policy", "purposeful",
                      "--math-sub")
        self.assert_verdict(run, "exact")
        self.assertTrue(run.result["mastered_level_moved"])
        self.assertGreater(run.result["coverage"]["kill"], 0)

    def test_the_last_levels_are_exact(self) -> None:
        # From mastered level 19 up, upstream's GPU env assigns levels differently from its CPU env. Play rarely gets
        # there, so these runs start the shared curriculum there.
        for level in rap.LAST_LEVELS:
            with self.subTest(level=level):
                run = harness(HARNESS, "--mode", "lockstep", *SMALL, "--policy", "purposeful", "--math-sub",
                              "--mastered-level", str(level))
                self.assert_verdict(run, "exact")
                self.assertEqual(run.result["mastered_level_start"], level)
                self.assertGreater(run.result["coverage"]["level_change"], 0)

    def test_the_contraction_barriers_hold_when_the_compiler_may_fuse(self) -> None:
        run = harness(FAST, "--mode", "lockstep", *SMALL, "--policy", "purposeful", "--math-sub")
        self.assert_verdict(run, "exact")

    def test_the_self_test_is_reported_as_the_first_divergence(self) -> None:
        for mode in ("lockstep", "free"):
            with self.subTest(mode=mode):
                run = harness(HARNESS, "--mode", mode, "--agents", "64", "--steps", "4", "--math-sub", "--self-test")
                self.assert_verdict(run, "detects")

    def test_the_speed_replay_check_passes_and_catches_a_skipped_slice(self) -> None:
        ok = harness(HARNESS, "--mode", "speed", "--agents", "256", "--steps", "16", "--repeats", "2")
        self.assert_verdict(ok, "speed")
        caught = harness(HARNESS, "--mode", "speed", "--agents", "256", "--steps", "16", "--repeats", "2",
                         "--speed-self-test")
        self.assertEqual(caught.code, 1)
        self.assert_verdict(caught, "replay_fails")

    @unittest.skipUnless(MUTANT_HARNESS.exists(), "make -C bench/cross-platform admiral-port-cpu")
    def test_the_self_test_fails_when_the_divergence_check_is_disabled(self) -> None:
        # The mutation check: built with ADMP_MUTANT_NO_DIVERGENCE_CHECK, the harness compares nothing, and the
        # battery's self-test run must then fail.
        run = harness(MUTANT_HARNESS, "--mode", "lockstep", "--agents", "64", "--steps", "4", "--math-sub",
                      "--self-test")
        got, reasons = verdict(run, "detects")
        self.assertEqual(got, "fail")
        self.assertIn("not the first divergence", reasons[0])


@dataclasses.dataclass(frozen=True)
class Mutant:
    name: str
    old: str  # must occur exactly once in the port
    new: str
    args: tuple[str, ...]
    signal: str  # initial, state, obs, reward, terminal, curriculum or any
    contract: bool = False  # compile with contraction allowed


MATCHED = ("--mode", "lockstep", "--math-sub")
MUTANTS = (
    Mutant("wind_rotated_with_sin_and_cos_swapped",
           "env->wind_vx = ADM_R(wind_x * rotation_cos) - ADM_R(wind_y * rotation_sin);",
           "env->wind_vx = ADM_R(wind_x * rotation_sin) - ADM_R(wind_y * rotation_cos);",
           (*MATCHED, *SMALL), "initial"),
    Mutant("ships_skipped_by_current_health", "if (ship->health_old <= 0.0f) continue;",
           "if (ship->health <= 0.0f) continue;", (*MATCHED, *SMALL, "--policy", "purposeful"), "state"),
    Mutant("wall_damage_a_fifth", "ship->health = fmax(0.0f, ship->health - 0.25f);",
           "ship->health = fmax(0.0f, ship->health - 0.2f);", (*MATCHED, *SMALL, "--scenario", "edges"), "state"),
    Mutant("x_observation_not_flipped", "obs[idx++] = flip * (2.0f * ship->x / cfg.width - 1.0f);",
           "obs[idx++] = (2.0f * ship->x / cfg.width - 1.0f);", (*MATCHED, *SMALL), "obs"),
    Mutant("kill_reward_dropped", "        adm_add_reward(env, rewards, ship->team_idx, cfg.reward_kill);\n", "",
           (*MATCHED, *SMALL, "--policy", "purposeful"), "reward"),
    Mutant("terminal_for_team_0_only", "        terminals[team] = 1.0f;\n", "        terminals[0] = 1.0f;\n",
           (*MATCHED, *SMALL, "--policy", "purposeful"), "terminal"),
    Mutant("mastery_needs_one_more_win", "if (curriculum->num_wins >= ADM_MASTERY_WINS) {",
           "if (curriculum->num_wins > ADM_MASTERY_WINS) {",
           (*MATCHED, "--agents", "1024", "--steps", "128", "--policy", "purposeful"), "curriculum"),
    Mutant("contraction_barrier_removed", rap.BARRIER, rap.NO_BARRIER, (*MATCHED, *SMALL, "--policy", "purposeful"),
           "any", contract=True),
    # Upstream's CPU env rules at the last levels (admiral.h:149-150 and 452-453), where its GPU env differs.
    Mutant("last_level_given_to_every_game_as_on_the_host",
           "static inline int adm_curriculum_level_for_env(int env_id, int current_level, int num_levels) {\n",
           "static inline int adm_curriculum_level_for_env(int env_id, int current_level, int num_levels) {\n"
           "    if (current_level == num_levels) return current_level;\n",
           (*MATCHED, *SMALL, "--mastered-level", "19"), "state"),
    Mutant("levels_not_cycled_once_all_are_mastered", "curriculum->total_games % cfg.num_levels + 1;",
           "cfg.num_levels;", (*MATCHED, *SMALL, "--mastered-level", "20"), "state"),
)


def compile_mutant(mutant: Mutant, workdir: Path, harness_obj: Path) -> Path:
    port = (REPO / "examples" / "puffer_admiral.metal").read_text()
    if port.count(mutant.old) != 1:
        raise AssertionError(f"{mutant.name}: {mutant.old!r} occurs {port.count(mutant.old)} times in the port")
    src = workdir / mutant.name
    src.mkdir()
    (src / "puffer_admiral.metal").write_text(port.replace(mutant.old, mutant.new))
    contraction = ["-ffp-contract=fast", *FMA_ARCH] if mutant.contract else ["-ffp-contract=off"]
    obj, exe = workdir / f"{mutant.name}.o", workdir / f"{mutant.name}_harness"
    subprocess.run([CXX, *PORT_FLAGS, *contraction, f"-I{src}", "-c", "parity/admiral_metal_cpu_port.cpp", "-o",
                    str(obj)], cwd=XP, check=True, capture_output=True)
    subprocess.run([CXX, str(harness_obj), str(obj), str(REFERENCE), "-lm", "-o", str(exe)], cwd=XP, check=True,
                   capture_output=True)
    return exe


def signalled(run: Run, signal: str) -> bool:
    result = run.result
    if signal == "initial":
        return result["initial"]["games"]["exact"] < result["initial"]["games"]["transitions"]
    if signal == "curriculum":
        return result["curriculum_steps_differing"] > 0
    if signal == "any":
        return bool(rap.lockstep_reasons(run.doc, trajectory_only=False))
    return result["steps"][f"{signal}_mismatch"] > 0


@unittest.skipUnless(REFERENCE.exists() and HARNESS.exists(), "make -C bench/cross-platform admiral-port-cpu")
class PortMutantsAreCaught(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.workdir = Path(cls.tmp.name)
        cls.harness_obj = cls.workdir / "admiral_metal_cpu.o"
        subprocess.run([CXX, *HARNESS_FLAGS, "-c", "parity/admiral_metal_cpu.cpp", "-o", str(cls.harness_obj)],
                       cwd=XP, check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_every_mutant_is_reported(self) -> None:
        for mutant in MUTANTS:
            with self.subTest(mutant=mutant.name):
                run = harness(compile_mutant(mutant, self.workdir, self.harness_obj), *mutant.args)
                self.assertEqual(verdict(run, "exact")[0], "fail")
                self.assertTrue(signalled(run, mutant.signal), f"{mutant.name} not seen as {mutant.signal}")

    def test_the_unmodified_port_passes_the_same_runs(self) -> None:
        for args in {m.args for m in MUTANTS}:
            with self.subTest(args=args):
                self.assertEqual(verdict(harness(HARNESS, *args), "exact")[0], "pass")


if __name__ == "__main__":
    unittest.main()
