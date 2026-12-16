"""Tests for parity/run_admiral_parity.py with a stand-in harness: how each declared expectation judges a run, the
report and its checksums, the dry run, and failures that must not pass (a mismatch, a divergence, a missed
self-test, a crash).

The stand-in prints reports shaped like the real harness's (parity/admiral_core.hpp). One test compares its keys with
the real emulated CUDA harness's when that is built (make -C bench/cross-platform admiral-cuda-emu), so the stand-in
cannot drift from the format the driver reads. A mutation check shows that the mismatch tests fail when the driver's
divergence checks are disabled.

Run from anywhere: python3 bench/cross-platform/tests/test_run_admiral_parity.py
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
sys.path.insert(0, str(XP / "parity"))

import run_admiral_parity as rap  # noqa: E402

EMU_HARNESS = XP / "build" / "admiral_parity_cuda_emu_strict"

# FAKE_MISMATCH: lockstep, natural or free makes those runs differ; FAKE_CRASH: every run exits 2;
# FAKE_SELF_TEST_MISSED: the self-test reports nothing; FAKE_REPLAY_DIFFERS: the speed replay check fails;
# FAKE_EPISODES: episodes per side in a free run (default 100, too few for the driver's equivalence tests).
FAKE_HARNESS = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
flag = lambda name: name in args
if os.environ.get("FAKE_CRASH"):
    sys.stderr.write("fake harness: crashed\n")
    sys.exit(2)
mode, agents, steps = opt("--mode"), int(opt("--agents")), int(opt("--steps"))
games, policy, matched = agents // 2, opt("--policy", "random"), flag("--math-sub")
mismatch = os.environ.get("FAKE_MISMATCH", "")
natural = not matched
math = {"steps": steps, "device_values": 0, "reference_passes": steps, "max_passes_in_a_step": 1, "override_misses": 0,
        "device_vs_host": {"sinf": {"calls": 10, "differ": 4, "max_ulp": 2},
                           "sqrtf": {"calls": 5, "differ": 0, "max_ulp": 0}} if matched else {}}
def tally(n, bad=0):
    return {"transitions": n, "exact": n - bad, "state_mismatch": bad, "log_mismatch": 0, "obs_mismatch": 0,
            "obs_only_mismatch": 0, "obs_values_differing": 0, "reward_mismatch": 0, "terminal_mismatch": 0,
            "groups": {"ships.x": {"values": bad, "max_ulp": 1}} if bad else {}}
first = {"step": 0, "game": 0, "first": {"kind": "state", "field": "ships[0].x", "ref": 1.0, "impl": 1.0000001,
         "ulp": 1}, "values_differing": 1, "values": []}
initial = {"games": tally(games), "curriculum_identical": True}
doc = {"tool": "admiral_parity", "backend": "fake", "mode": mode, "reference_build": "strict", "device": "fake device",
       "policy": policy, "agents": agents, "games": games, "steps": steps, "seed": 1, "reference_ftz": flag("--ref-ftz"),
       "math_substituted": matched, "self_test": flag("--self-test"), "scenario": opt("--scenario", "none"),
       "reset_math": dict(math, steps=1)}
code, differs = 0, False
if mode == "lockstep":
    bad = 3 if mismatch == "lockstep" and matched or mismatch == "natural" and natural else 0
    self_test = flag("--self-test") and not os.environ.get("FAKE_SELF_TEST_MISSED")
    bad = max(bad, 1 if self_test else 0)
    differs = bad > 0
    doc["result"] = {"initial": initial, "steps": tally(games * steps, bad), "coverage": {"episode_end": 1},
                     "first_divergence": first if bad else None, "curriculum_steps_differing": 0,
                     "mastered_level_start": 0, "mastered_level_end": 0, "mastered_level_moved": False,
                     "subnormals": {"pre_state": 0, "post_state_obs_or_reward": 0}, "math": math}
elif mode == "free":
    diverged = 5 if mismatch == "free" and matched else 0
    differs = diverged > 0 or natural
    split = {"games_never_diverged": games - diverged,
             "first_step": {"min": 7, "p10": 7, "median": 9, "p90": 11, "max": 12} if diverged else None,
             "first_group": {"ships.x": diverged} if diverged else {}}
    moved = policy == "purposeful"
    count = int(os.environ.get("FAKE_EPISODES", "100"))
    episodes = {"episodes": count, "mean_ticks": 20.0, "episodes_by_level": [count] + [0] * 19}
    doc["result"] = {"initial": initial, "any_value": split, "trajectory": split,
                     "curriculum": {"first_divergence_step": None, "mastered_level_first_divergence_step": None,
                                    "mastered_level_start_reference": 0, "mastered_level_start_impl": 0,
                                    "mastered_level_end_reference": 4 if moved else 0,
                                    "mastered_level_end_impl": 4 if moved else 0,
                                    "mastered_level_first_move_step_reference": 5 if moved else None,
                                    "mastered_level_first_move_step_impl": 5 if moved else None,
                                    "fixed_curriculum": not moved},
                     "reference_episodes": episodes, "impl_episodes": dict(episodes),
                     "first_divergence": first if diverged else None, "first_trajectory_divergence": None,
                     "math": math}
    path = opt("--episodes-csv")
    if path:
        with open(path, "w") as f:
            f.write("impl,game,end_step,level,ticks,kills,adv_kills,outcome,adv_won,return_team0,return_team1,damage\n")
            for who in ("reference", "fake"):
                for i in range(count):
                    f.write(f"{who},{i % games},{i % steps},1,{10 + i % 7},{i % 3},{i % 2},1,1,0.5,{-0.5 + i % 5},1.5\n")
else:
    replay = not flag("--speed-self-test") and not os.environ.get("FAKE_REPLAY_DIFFERS")
    rate = [1.0e6, 1.1e6, 0.9e6, 1.05e6, 1.0e6][:int(opt("--repeats"))]
    doc["result"] = {"submission": "fake", "steps_per_block": steps, "warmup_blocks": 1, "repeats": len(rate),
                     "agent_steps_per_block": agents * steps, "median_agent_steps_per_s": 1.0e6,
                     "median_game_steps_per_s": 5.0e5, "replayed_steps": (len(rate) + 1) * steps,
                     "replay_identical": replay, "self_test": flag("--speed-self-test"),
                     "block_seconds": [agents * steps / r for r in rate], "agent_steps_per_s": rate}
    code = 0 if replay else 1
log = opt("--mismatch-log")
if log:
    with open(log, "w") as f:
        f.write('{"phase":"lockstep","step":0,"game":0}\n' if differs else "")
print(json.dumps(doc))
sys.exit(code)
'''

FAKE_ENV = ("FAKE_MISMATCH", "FAKE_CRASH", "FAKE_SELF_TEST_MISSED", "FAKE_REPLAY_DIFFERS", "FAKE_EPISODES")


class Battery:
    """One run of the driver against the stand-in, in a temporary directory."""

    def __init__(self, backend: str = "metal", extra: tuple[str, ...] = (), **fake_env: str) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.harness = root / "fake_harness.py"
        self.harness.write_text(FAKE_HARNESS)
        self.harness.chmod(self.harness.stat().st_mode | stat.S_IEXEC)
        self.out = root / "out"
        env = {k: v for k, v in os.environ.items() if k not in FAKE_ENV} | fake_env
        stdout = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(stdout):
            self.code = rap.main(["--backend", backend, "--quick", "--no-build", "--harness", str(self.harness),
                                  "--out", str(self.out), *extra])
        self.stdout = stdout.getvalue()
        self.report = json.loads((self.out / "parity_report.json").read_text())
        self.verdicts = {r["name"]: r["verdict"] for r in self.report["runs"]}

    def close(self) -> None:
        self.tmp.cleanup()


def battery(test: unittest.TestCase, backend: str = "metal", extra: tuple[str, ...] = (), **fake_env: str) -> Battery:
    b = Battery(backend, extra, **fake_env)
    test.addCleanup(b.close)
    return b


class PassingBattery(unittest.TestCase):
    def test_every_run_passes_when_the_harness_matches(self) -> None:
        b = battery(self)
        self.assertEqual(b.code, 0)
        self.assertTrue(b.report["summary"]["matched_all_exact"])
        self.assertEqual(b.report["summary"]["failed"], [])
        self.assertTrue(b.report["summary"]["env_only"]["measured"])
        self.assertEqual(len(b.report["runs"]), len(rap.plan("metal", True)))
        self.assertNotIn("fail", b.verdicts.values())
        self.assertEqual(b.verdicts["lockstep_natural_random"], "measured")
        self.assertEqual(b.verdicts["self_test_lockstep"], "pass")
        self.assertEqual(b.verdicts["speed_self_test"], "pass")
        self.assertTrue(b.report["summary"]["env_only"]["valid"])

    def test_the_report_records_the_curriculum_caveat(self) -> None:
        b = battery(self)
        self.assertEqual(b.report["summary"]["curriculum_moved_in"], ["free_matched_purposeful", "free_natural_purposeful"])
        likes = {t["run"]: t["like_for_like"] for t in b.report["equivalence"]}
        self.assertFalse(likes["free_natural_purposeful"])
        self.assertTrue(likes["free_natural_random"])
        self.assertTrue(all("too few" in t["note"] for t in b.report["equivalence"]))

    def test_free_running_episodes_get_equivalence_tests(self) -> None:
        b = battery(self, FAKE_EPISODES="1000")
        tests = {(t["run"], t["metric"]): t for t in b.report["equivalence"]}
        self.assertEqual(len(tests), 3 * len(rap.EPISODE_METRICS))
        self.assertEqual(tests[("free_natural_random", "episode_ticks")]["verdict"], "identical")
        self.assertTrue(tests[("free_natural_random", "episode_return_team0")]["identical_constant"])
        counted = sum(b.report["summary"]["equivalence_verdicts"].values())
        self.assertEqual(counted, 2 * len(rap.EPISODE_METRICS))  # the purposeful run's curriculum moved

    def test_every_file_is_in_the_checksums(self) -> None:
        b = battery(self)
        sums = dict(reversed(line.split("  ", 1)) for line in (b.out / "SHA256SUMS").read_text().splitlines())
        files = {p.name for p in b.out.iterdir() if p.name != "SHA256SUMS"}
        self.assertEqual(set(sums), files)
        for name, digest in sums.items():
            self.assertEqual(hashlib.sha256((b.out / name).read_bytes()).hexdigest(), digest)
        self.assertFalse(any(name.endswith(".mismatches.jsonl") for name in files))  # kept only when a run fails
        self.assertIn("free_natural_random.episodes.csv.gz", files)
        self.assertNotIn("free_matched_random.episodes.csv.gz", files)

    def test_the_record_holds_no_path_of_the_machine_that_made_it(self) -> None:
        b = battery(self)
        for path in sorted(b.out.iterdir()):
            data = path.read_bytes()
            text = (gzip.decompress(data) if path.suffix == ".gz" else data).decode()
            with self.subTest(file=path.name):
                self.assertNotIn(str(b.out), text)
                self.assertNotIn(str(b.out.resolve()), text)
        commands = {r["name"]: r["command"] for r in b.report["runs"]}
        self.assertTrue(commands["lockstep_natural_random"].endswith(
            " --mismatch-log <out>/lockstep_natural_random.mismatches.jsonl"))
        self.assertIn(" --episodes-csv <out>/free_natural_random.episodes.csv ", commands["free_natural_random"])
        self.assertIn(" --port <out>/lockstep_matched_no_fp_barrier_purposeful.metal ",
                      commands["lockstep_matched_no_fp_barrier_purposeful"])

    def test_the_no_barrier_run_gets_a_port_with_only_the_barrier_removed(self) -> None:
        b = battery(self)
        mutated = (b.out / "lockstep_matched_no_fp_barrier_purposeful.metal").read_text()
        port = rap.PORT.read_text()
        self.assertEqual(mutated, port.replace(rap.BARRIER, rap.NO_BARRIER))
        self.assertNotEqual(mutated, port)

    def test_speed_runs_can_be_left_out_with_a_reason(self) -> None:
        b = battery(self, extra=("--skip-speed", "machine busy"))
        self.assertEqual(b.code, 0)
        self.assertFalse([name for name in b.verdicts if name.startswith("speed_")])
        self.assertEqual(len(b.verdicts), len(rap.plan("metal", True)) - 2)
        self.assertEqual(b.report["summary"]["env_only"], {"measured": False, "reason": "machine busy"})
        self.assertEqual(b.report["declared"]["speed"], "not measured (machine busy)")
        self.assertTrue(b.report["summary"]["matched_all_exact"])

    def test_math_differences_are_summed_over_the_unmodified_port_matched_lockstep_runs(self) -> None:
        b = battery(self)
        runs = [spec for spec in rap.plan("metal", True) if spec["name"].startswith("lockstep_")
                and "--math-sub" in spec["args"] and "no_fp_barrier" not in spec["name"]]
        parts = 2 * len(runs)  # each run's reset and steps
        self.assertGreater(len(runs), 5)
        self.assertEqual(b.report["summary"]["math_device_vs_host"],
                         {"sinf": {"calls": 10 * parts, "differ": 4 * parts, "max_ulp": 2},
                          "sqrtf": {"calls": 5 * parts, "differ": 0, "max_ulp": 0}})
        subnormals = b.report["summary"]["subnormals"]
        self.assertIn("lockstep_natural_random", subnormals)
        self.assertNotIn("free_natural_random", subnormals)

    def test_measured_runs_never_fail_the_battery(self) -> None:
        b = battery(self, FAKE_MISMATCH="natural")
        self.assertEqual(b.code, 0)
        self.assertEqual(b.verdicts["lockstep_natural_purposeful"], "measured")
        self.assertTrue(b.report["summary"]["matched_all_exact"])


class FailingBattery(unittest.TestCase):
    def test_a_lockstep_mismatch_fails_the_run_and_the_battery(self) -> None:
        b = battery(self, FAKE_MISMATCH="lockstep")
        self.assertEqual(b.code, 1)
        self.assertEqual(b.verdicts["lockstep_matched_random"], "fail")
        self.assertFalse(b.report["summary"]["matched_all_exact"])
        reasons = next(r["reasons"] for r in b.report["runs"] if r["name"] == "lockstep_matched_random")
        self.assertIn("transitions differ", reasons[0])

    def test_only_failed_runs_keep_their_mismatch_logs(self) -> None:
        b = battery(self, FAKE_MISMATCH="lockstep")
        logs = sorted(p.name for p in b.out.glob("*.mismatches.jsonl"))
        failed = sorted(f"{name}.mismatches.jsonl" for name, v in b.verdicts.items() if v == "fail")
        self.assertEqual(logs, failed)
        self.assertIn("lockstep_matched_random.mismatches.jsonl", logs)
        self.assertIn("lockstep_matched_random.mismatches.jsonl", (b.out / "SHA256SUMS").read_text())

    def test_a_free_running_divergence_fails_never_diverge(self) -> None:
        b = battery(self, FAKE_MISMATCH="free")
        self.assertEqual(b.code, 1)
        self.assertEqual(b.verdicts["free_matched_sticky"], "fail")
        self.assertEqual(b.verdicts["free_natural_sticky"], "measured")

    def test_a_natural_mismatch_fails_where_natural_runs_must_be_exact(self) -> None:
        b = battery(self, "cuda-emu", FAKE_MISMATCH="natural")
        self.assertEqual(b.code, 1)
        self.assertEqual(b.verdicts["lockstep_natural_random"], "fail")

    def test_a_self_test_that_reports_nothing_fails(self) -> None:
        b = battery(self, FAKE_SELF_TEST_MISSED="1")
        self.assertEqual(b.code, 1)
        self.assertEqual(b.verdicts["self_test_lockstep"], "fail")

    def test_a_crashing_harness_is_an_error_not_a_pass(self) -> None:
        b = battery(self, FAKE_CRASH="1")
        self.assertEqual(b.code, 1)
        self.assertEqual(set(b.verdicts.values()), {"error"})
        self.assertFalse(b.report["summary"]["matched_all_exact"])
        self.assertIn("crashed", b.report["runs"][0]["reasons"][0])

    def test_a_failed_replay_invalidates_only_the_speed_figure(self) -> None:
        b = battery(self, FAKE_REPLAY_DIFFERS="1")
        self.assertEqual(b.code, 0)
        self.assertEqual(b.verdicts["speed_env_only"], "fail")
        self.assertFalse(b.report["summary"]["env_only"]["valid"])
        self.assertTrue(b.report["summary"]["matched_all_exact"])  # a speed figure is not a parity verdict


class DryRun(unittest.TestCase):
    def test_the_dry_run_lists_every_run_and_writes_nothing(self) -> None:
        for backend in rap.BACKENDS:
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    code = rap.main(["--backend", backend, "--dry-run", "--out", str(Path(tmp) / "out")])
                lines = stdout.getvalue().splitlines()
                self.assertEqual(code, 0)
                self.assertEqual(len(lines), len(rap.plan(backend, False)))
                self.assertFalse((Path(tmp) / "out").exists())
                self.assertTrue(all(line.split()[0] in (*rap.STRICT_EXPECTATIONS, "measure", "speed")
                                    for line in lines))

    def test_a_dry_run_without_speed_lists_no_speed_run(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rap.main(["--backend", "cuda", "--dry-run", "--skip-speed", "machine busy"])
        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(lines), len(rap.plan("cuda", False)) - 2)
        self.assertFalse(any("--mode speed" in line for line in lines))

    def test_every_backend_runs_matched_lockstep_free_self_test_and_speed(self) -> None:
        for backend in rap.BACKENDS:
            with self.subTest(backend=backend):
                expects = {spec["expect"] for spec in rap.plan(backend, False)}
                self.assertLessEqual({"exact", "never_diverge", "detects", "speed", "replay_fails"}, expects)
                names = [spec["name"] for spec in rap.plan(backend, False)]
                self.assertEqual(len(names), len(set(names)))
                last = {spec["name"]: spec for spec in rap.plan(backend, False) if "--mastered-level" in spec["args"]}
                self.assertEqual(len(last), len(rap.LAST_LEVELS))
                self.assertTrue(all(spec["expect"] == "exact" for spec in last.values()))


class MutationCheck(unittest.TestCase):
    """With the driver's divergence checks disabled, the mismatch tests above must fail."""

    def run_test(self, name: str) -> unittest.TestResult:
        result = unittest.TestResult()
        FailingBattery(name).run(result)
        return result

    def test_the_mismatch_tests_pass_with_the_checks_in_place(self) -> None:
        for name in ("test_a_lockstep_mismatch_fails_the_run_and_the_battery",
                     "test_a_free_running_divergence_fails_never_diverge"):
            with self.subTest(name=name):
                self.assertTrue(self.run_test(name).wasSuccessful())

    def test_disabled_checks_make_the_mismatch_tests_fail(self) -> None:
        with mock.patch.object(rap, "lockstep_reasons", lambda doc, trajectory_only: []), \
                mock.patch.object(rap, "free_reasons", lambda doc, key: []):
            for name in ("test_a_lockstep_mismatch_fails_the_run_and_the_battery",
                         "test_a_free_running_divergence_fails_never_diverge"):
                with self.subTest(name=name):
                    self.assertFalse(self.run_test(name).wasSuccessful())


@unittest.skipUnless(EMU_HARNESS.exists(), "make -C bench/cross-platform admiral-cuda-emu builds the real harness")
class StandInMatchesTheRealFormat(unittest.TestCase):
    def keys(self, doc: object, prefix: str = "") -> set[str]:
        if not isinstance(doc, dict):
            return set()
        out = set()
        for k, v in doc.items():
            out |= {prefix + k} | self.keys(v, prefix + k + ".")
        return out

    def test_every_key_the_stand_in_writes_is_one_the_real_harness_writes(self) -> None:
        cases = (["--mode", "lockstep", "--agents", "64", "--steps", "4", "--math-sub", "--self-test"],
                 ["--mode", "free", "--agents", "64", "--steps", "40", "--policy", "purposeful", "--math-sub"],
                 ["--mode", "speed", "--agents", "64", "--steps", "4", "--repeats", "2"])
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.py"
            fake.write_text(FAKE_HARNESS)
            for args in cases:
                with self.subTest(mode=args[1]):
                    real = subprocess.run([str(EMU_HARNESS), *args], cwd=REPO, capture_output=True, text=True,
                                          check=True)
                    env = {k: v for k, v in os.environ.items() if k not in FAKE_ENV}
                    stand_in = subprocess.run([sys.executable, str(fake), *args], cwd=REPO, capture_output=True,
                                              text=True, check=True, env=env)
                    missing = self.keys(json.loads(stand_in.stdout)) - self.keys(json.loads(real.stdout))
                    self.assertEqual(missing, set())


if __name__ == "__main__":
    unittest.main()
