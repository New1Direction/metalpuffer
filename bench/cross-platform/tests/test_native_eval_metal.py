"""Native evaluation (the parity harness's --mode native) on this Mac's GPU.

Here the backend's env is the Metal port of breakout.cu, computing with Metal's own sin and cos. The reference side
must still play exactly the evaluator's episodes: both are the fma reference build. The native side may part from
it. Metal's precise::sin and precise::cos are not correctly rounded on about 46% of paddle angles
(compatibility.md), so a launch can differ by an ulp. With the host's values substituted (lockstep --trig-sub) the
port is bit-identical to the reference, but native mode refuses that option: these tests see the port's own
arithmetic.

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

    def play(self, policy: str) -> tuple[dict, list[dict[str, str]]]:
        csv_path = self.dir / "native.csv"
        done = run([str(HARNESS), "--mode", "native", "--eval-policy", policy, "--envs", str(ENVS), "--seed",
                    str(SEED), "--episodes-csv", str(csv_path)])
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

    def test_the_ports_own_arithmetic_makes_episodes_part(self) -> None:
        doc, per_env = self.play("uniform")
        parted = [r for r in per_env if r["diverged_at"] != "-1"]
        self.assertTrue(parted, "no env parted from the reference: are Metal's sin and cos now correctly rounded?")
        self.assertEqual(doc["result"]["paired"]["never_diverged"], ENVS - len(parted))
        self.assertTrue(all(int(r["diverged_at"]) >= 0 for r in parted))


if __name__ == "__main__":
    unittest.main()
