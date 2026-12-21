"""Native evaluation (the parity harness's --mode native) on this Mac's GPU.

The archived stock plugin is the historical negative control. Its native Metal trig
loses bitwise agreement on the frozen uniform-policy sample. The current integrated
plugin must pass the same comparison. The reference side must also agree with
breakout_eval independently. No test uses --trig-sub or an external correction table.

Needs the Metal GPU. Run from anywhere: python3 bench/cross-platform/tests/test_native_eval_metal.py
(after make -C bench/cross-platform build/breakout_parity_fma eval)
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_eval import EVAL, PUFFER_FLOATS, random_floats, train_mpw

XP = Path(__file__).resolve().parents[1]
REPO = XP.parents[1]
HARNESS = XP / "build" / "breakout_parity_fma"
ENVS = 256
SEED = 900002
HISTORICAL = REPO / "bench/head_to_head/historical/stock.metal"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=900)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@unittest.skipUnless(sys.platform == "darwin" and HARNESS.exists() and EVAL.exists(),
                     "needs the Metal harness and the evaluator: make -C bench/cross-platform build/breakout_parity_fma"
                     " eval")
class NativeEvalOnMetal(unittest.TestCase):
    tmp: tempfile.TemporaryDirectory
    dir: Path
    policies: list[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        weights = cls.dir / "random.bin"
        weights.write_bytes(random_floats(PUFFER_FLOATS, seed=21, scale=0.5))
        # uniform, a recurrent PufferLib policy, and a MetalPuffer policy: each kind reads its own observation format
        cls.policies = ["uniform", f"puffer:{weights}", f"mpw:{train_mpw(cls.dir)}"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def play(self, policy: str, *, historical: bool = False, obs: str = "fp16") -> tuple[dict, list[dict[str, str]]]:
        csv_path = self.dir / "native.csv"
        plugin = ["--plugin", str(HISTORICAL)] if historical else []
        done = run([str(HARNESS), "--mode", "native", "--eval-policy", policy, "--envs", str(ENVS), "--seed",
                    str(SEED), "--episodes-csv", str(csv_path), "--obs", obs, *plugin])
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout), rows(csv_path)

    def evaluate(self, policy: str) -> tuple[dict, dict[int, dict[str, str]]]:
        csv_path = self.dir / "evaluator.csv"
        done = run([str(EVAL), "--policy", policy, "--envs", str(ENVS), "--seed", str(SEED), "--episodes-csv",
                    str(csv_path)])
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout), {int(r["env"]): r for r in rows(csv_path)}

    def test_the_reference_side_plays_the_evaluators_episodes(self) -> None:
        for policy in self.policies:
            with self.subTest(policy=policy):
                doc, per_env = self.play(policy)
                evaluator, want = self.evaluate(policy)
                self.assertEqual(sorted(int(r["env"]) for r in per_env), sorted(want))
                for row in per_env:
                    expected = want[int(row["env"])]
                    self.assertEqual((float(row["reference_score"]), int(row["reference_steps"]),
                                      int(row["reference_truncated"])),
                                     (float(expected["score"]), int(expected["steps"]), int(expected["truncated"])))
                self.assertEqual(doc["result"]["reference"]["score_mean"], evaluator["score_mean"])
                self.assertEqual(doc["result"]["policy_kind"], evaluator["policy_kind"])

    def test_current_port_matches_reference_episodes(self) -> None:
        # At full observation precision every policy gets the same inputs. With
        # FP16 storage, the uniform policy is independent of input rounding.
        for obs, policy in [("fp16", "uniform"), *(("fp32", p) for p in self.policies)]:
            with self.subTest(obs=obs, policy=policy):
                doc, per_env = self.play(policy, obs=obs)
                self.assertEqual(doc["result"]["paired"]["never_diverged"], ENVS)
                self.assertEqual(sorted(int(r["env"]) for r in per_env), list(range(ENVS)))
                for row in per_env:
                    self.assertEqual(row["diverged_at"], "-1")
                    for key in ("score", "steps", "truncated"):
                        self.assertEqual(row["native_"+key], row["reference_"+key])

    def test_historical_port_reproduces_divergence(self) -> None:
        doc, per_env = self.play("uniform", historical=True)
        parted = [r for r in per_env if r["diverged_at"] != "-1"]
        self.assertTrue(parted, "archived arithmetic no longer exposes the known divergence")
        self.assertEqual(doc["result"]["paired"]["never_diverged"], ENVS - len(parted))
        self.assertTrue(all(int(r["diverged_at"]) >= 0 for r in parted))


if __name__ == "__main__":
    unittest.main()
