"""Native evaluation (the parity harness's --mode native), on the host emulation of the CUDA harness.

In native mode one policy plays two copies of each env in lockstep: the reference env, as the evaluator plays it,
and the backend's own env. Both sides use the evaluator's held-out launch coin flips, its random draws and its
sampler, so an env's two episodes are paired. The emulated CUDA env is bit-identical to the reference
(tests/test_cuda_emu.py), so here both sides must play exactly the same episodes, and the reference side must play
exactly the evaluator's. That tests the mode's bookkeeping on the CPU. On a GPU, the difference between the two
sides is what the env's own arithmetic does to a policy.

Run from anywhere: python3 bench/cross-platform/tests/test_native_eval.py
(after make -C bench/cross-platform cuda-emu build/breakout_eval_strict)
"""
from __future__ import annotations

import csv
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_eval import PUFFER_FLOATS, random_floats

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
HARNESS = XP / "build" / "breakout_parity_cuda_emu_strict"
EVALUATOR = XP / "build" / "breakout_eval_strict"  # the evaluator on the same (strict) reference build
ENVS = 64
SEED = 900002
NONFINITE_EXIT = 3  # as breakout_eval: a policy with a non-finite logit has no score
SIDE_KEYS = ("score", "steps", "truncated")


def native(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(HARNESS), "--mode", "native", *args], cwd=REPO, capture_output=True, text=True,
                          timeout=600)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class NativeEvalOnTheEmulation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        weights = self.dir / "random.bin"
        weights.write_bytes(random_floats(PUFFER_FLOATS, seed=21, scale=0.5))
        self.policies = ("uniform", f"puffer:{weights}")  # the second is recurrent: its state resets per episode

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def play(self, policy: str, *args: str) -> tuple[dict, list[dict[str, str]]]:
        csv_path = self.dir / "native.csv"
        done = native("--eval-policy", policy, "--envs", str(ENVS), "--seed", str(SEED), "--episodes-csv",
                      str(csv_path), *args)
        if done.returncode != 0:
            raise AssertionError(f"native mode exited {done.returncode}: {done.stderr}")
        return json.loads(done.stdout), rows(csv_path)

    def test_both_sides_play_the_same_episodes(self) -> None:
        for policy in self.policies:
            with self.subTest(policy=policy):
                doc, per_env = self.play(policy)
                result = doc["result"]
                self.assertEqual(doc["mode"], "native")
                self.assertEqual(result["eval_policy"], policy)
                self.assertFalse(result["self_test"])
                self.assertEqual(sorted(int(r["env"]) for r in per_env), list(range(ENVS)))
                self.assertEqual(result["reference"]["episodes"], ENVS)
                self.assertEqual(result["reference"], result["native"])
                self.assertEqual(result["paired"], {"envs": ENVS, "never_diverged": ENVS, "mean_diff": 0,
                                                    "sd_diff": 0})
                for row in per_env:
                    self.assertEqual(row["diverged_at"], "-1")
                    for key in SIDE_KEYS:
                        self.assertEqual(row[f"reference_{key}"], row[f"native_{key}"])

    def test_the_reference_side_plays_the_evaluators_episodes(self) -> None:
        for policy in self.policies:
            with self.subTest(policy=policy):
                doc, per_env = self.play(policy)
                csv_path = self.dir / "evaluator.csv"
                done = subprocess.run([str(EVALUATOR), "--policy", policy, "--envs", str(ENVS), "--seed", str(SEED),
                                       "--episodes-csv", str(csv_path)], cwd=REPO, capture_output=True, text=True,
                                      timeout=600)
                self.assertEqual(done.returncode, 0, done.stderr)
                evaluator = json.loads(done.stdout)
                want = {int(r["env"]): r for r in rows(csv_path)}
                self.assertEqual(len(want), ENVS)
                for row in per_env:
                    expected = want[int(row["env"])]
                    self.assertEqual(float(row["reference_score"]), float(expected["score"]))
                    self.assertEqual(int(row["reference_steps"]), int(expected["steps"]))
                    self.assertEqual(int(row["reference_truncated"]), int(expected["truncated"]))
                self.assertEqual(doc["result"]["reference"]["score_mean"], evaluator["score_mean"])
                self.assertEqual(doc["result"]["policy_kind"], evaluator["policy_kind"])

    def test_some_episodes_score_so_the_comparison_is_not_vacuous(self) -> None:
        _, per_env = self.play("uniform")
        self.assertGreater(sum(float(r["reference_score"]) for r in per_env), 0)
        self.assertGreater(len({r["reference_steps"] for r in per_env}), 1)

    def test_a_step_cap_truncates_every_episode_on_both_sides(self) -> None:
        doc, per_env = self.play("uniform", "--max-steps", "20")
        self.assertEqual(doc["result"]["max_steps"], 20)
        for side in ("reference", "native"):
            self.assertEqual(doc["result"][side]["truncated"], ENVS)
        for row in per_env:
            self.assertEqual((row["reference_steps"], row["reference_truncated"]), ("20", "1"))
            self.assertEqual((row["native_steps"], row["native_truncated"]), ("20", "1"))

    def test_the_self_test_makes_only_env_0_diverge_after_its_first_step(self) -> None:
        doc, per_env = self.play("uniform", "--native-self-test")
        self.assertTrue(doc["result"]["self_test"])
        self.assertEqual(doc["result"]["paired"]["never_diverged"], ENVS - 1)
        diverged = {int(r["env"]): int(r["diverged_at"]) for r in per_env}
        self.assertEqual(diverged[0], 1)
        self.assertEqual([env for env, step in diverged.items() if step != -1], [0])

    def test_the_mode_needs_a_policy(self) -> None:
        done = native("--envs", "8")
        self.assertEqual(done.returncode, 2)
        self.assertIn("--eval-policy", done.stderr)

    def test_the_mode_refuses_options_that_change_how_the_reference_plays(self) -> None:
        for option in ("--trig-sub", "--ref-ftz"):
            with self.subTest(option=option):
                done = native("--eval-policy", "uniform", "--envs", "8", option)
                self.assertEqual(done.returncode, 2)
                self.assertIn(option, done.stderr)

    def test_an_unknown_policy_spec_is_rejected(self) -> None:
        done = native("--eval-policy", "bogus:x", "--envs", "8")
        self.assertEqual(done.returncode, 2)

    def test_a_policy_with_a_nan_weight_is_unscorable(self) -> None:
        weights = bytearray(random_floats(PUFFER_FLOATS, 4, 0.1))
        weights[-4:] = struct.pack("<f", float("nan"))  # the last decoder bias
        nan = self.dir / "nan.bin"
        nan.write_bytes(bytes(weights))
        done = native("--eval-policy", f"puffer:{nan}", "--envs", "16", "--seed", "3")
        self.assertEqual(done.returncode, NONFINITE_EXIT, done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual(report["error"], "nonfinite_logits")
        self.assertEqual(report["side"], "reference")  # the reference side decides first
        self.assertEqual(report["env_step"], 0)


if __name__ == "__main__":
    unittest.main()
