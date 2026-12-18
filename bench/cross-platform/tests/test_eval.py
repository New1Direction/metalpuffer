"""Tests for the independent Breakout evaluator (eval/breakout_eval.c).

Build first: make -C bench/cross-platform eval (builds breakout_eval and eval_logits). Run from the repository root:
python3 bench/cross-platform/tests/test_eval.py
"""

from __future__ import annotations

import csv
import json
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "bench" / "cross-platform"
EVAL = BENCH / "build" / "breakout_eval"
LOGITS = BENCH / "build" / "eval_logits"
METALPUFFER = REPO / "metalpuffer"
PLUGIN = REPO / "examples" / "puffer_breakout.metal"
INI_DIR = BENCH / "reference" / "pufferlib" / "config"
PUFFER_FLOATS = 16192  # breakout.ini policy: 32x118 encoder, 4x32 decoder, 4 MinGRU layers of 96x32
MPW_HEADER_BYTES = 128  # sizeof(MPInferHeader) for .mpw version 5 (runtime/puffernet.h)
SMALL_BATCH = 7  # as in eval/eval_logits.c
LARGE_BATCH = 64
NONFINITE_EXIT = 3  # breakout_eval's exit status for a policy whose logits are not all finite


def evaluate(policy: str, *args: str, csv_path: Path | None = None) -> dict:
    cmd = [str(EVAL), "--policy", policy, "--ini-dir", str(INI_DIR), *args]
    if csv_path is not None:
        cmd += ["--episodes-csv", str(csv_path)]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise AssertionError(f"{cmd} failed: {done.stderr}")
    return json.loads(done.stdout)


def random_floats(count: int, seed: int, scale: float) -> bytes:
    rng = random.Random(seed)
    return struct.pack(f"<{count}f", *(rng.gauss(0.0, scale) for _ in range(count)))


def train_mpw(directory: Path) -> Path:
    """A tiny MetalPuffer Breakout policy (H32, 4 layers), converted to .mpw."""
    ckpt, mpw = directory / "mp.ckpt", directory / "mp.mpw"
    train = [str(METALPUFFER), "--env-metal", str(PLUGIN), "--num-envs", "256", "--bptt", "16", "--hidden", "32",
             "--layers", "4", "--total-steps", "4096", "--no-tui", "--save", str(ckpt)]
    if subprocess.run(train, cwd=REPO, capture_output=True, timeout=300).returncode != 0:
        raise AssertionError("training the tiny policy failed")
    conv = subprocess.run([str(METALPUFFER), "--convert", str(ckpt), str(mpw)], cwd=REPO, capture_output=True,
                          timeout=120)
    if conv.returncode != 0:
        raise AssertionError("--convert failed")
    return mpw


def episodes(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


@unittest.skipUnless(EVAL.exists(), "build the evaluator first: make -C bench/cross-platform eval")
class EvaluatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_self_test_passes(self) -> None:
        done = subprocess.run([str(EVAL), "--self-test"], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout)["self_test"], "pass")

    def test_zero_pufferlib_weights_play_exactly_like_the_uniform_policy(self) -> None:
        zero = self.dir / "zero.bin"
        zero.write_bytes(bytes(4 * PUFFER_FLOATS))
        evaluate("uniform", "--envs", "128", "--seed", "5", csv_path=self.dir / "u.csv")
        result = evaluate(f"puffer:{zero}", "--envs", "128", "--seed", "5", csv_path=self.dir / "p.csv")
        self.assertEqual(result["policy_kind"], "pufferlib")
        self.assertEqual((self.dir / "u.csv").read_bytes(), (self.dir / "p.csv").read_bytes())

    @unittest.skipUnless(sys.platform == "darwin" and METALPUFFER.exists(), "needs macOS and a built metalpuffer")
    def test_zero_metalpuffer_weights_play_exactly_like_the_uniform_policy(self) -> None:
        mpw, zero = train_mpw(self.dir), self.dir / "zero.mpw"
        data = mpw.read_bytes()
        zero.write_bytes(data[:MPW_HEADER_BYTES] + bytes(len(data) - MPW_HEADER_BYTES))
        evaluate("uniform", "--envs", "128", "--seed", "5", csv_path=self.dir / "u.csv")
        result = evaluate(f"mpw:{zero}", "--envs", "128", "--seed", "5", csv_path=self.dir / "m.csv")
        self.assertEqual(result["policy_kind"], "metalpuffer")
        self.assertEqual((self.dir / "u.csv").read_bytes(), (self.dir / "m.csv").read_bytes())
        trained = evaluate(f"mpw:{mpw}", "--envs", "64", "--seed", "5")
        self.assertEqual(trained["episodes"], 64)

    def test_an_env_plays_the_same_episodes_in_any_batch_size(self) -> None:
        evaluate("uniform", "--envs", str(SMALL_BATCH), "--seed", "9", csv_path=self.dir / "small.csv")
        evaluate("uniform", "--envs", str(LARGE_BATCH), "--seed", "9", csv_path=self.dir / "large.csv")
        large = [row for row in episodes(self.dir / "large.csv") if int(row["env"]) < SMALL_BATCH]
        self.assertEqual(episodes(self.dir / "small.csv"), large)

    def assert_same_logits_in_any_batch(self, policy: str) -> None:
        done = subprocess.run([str(LOGITS), policy, "256"], cwd=REPO, capture_output=True, text=True, timeout=300)
        self.assertIn(done.returncode, (0, 1), done.stderr)
        result = json.loads(done.stdout)
        self.assertGreater(result["max_abs_logit"], 0.1, "the policy's logits must not be trivial")
        self.assertEqual(result["mismatches"], 0, result)
        self.assertEqual(done.returncode, 0)

    def test_a_pufferlib_policy_gives_each_env_the_same_logits_in_any_batch(self) -> None:
        weights = self.dir / "random.bin"
        weights.write_bytes(random_floats(PUFFER_FLOATS, seed=11, scale=0.5))
        self.assert_same_logits_in_any_batch(f"puffer:{weights}")

    @unittest.skipUnless(sys.platform == "darwin" and METALPUFFER.exists(), "needs macOS and a built metalpuffer")
    def test_a_metalpuffer_policy_gives_each_env_the_same_logits_in_any_batch(self) -> None:
        data = train_mpw(self.dir).read_bytes()
        weights = self.dir / "random.mpw"
        count = (len(data) - MPW_HEADER_BYTES) // 4
        weights.write_bytes(data[:MPW_HEADER_BYTES] + random_floats(count, seed=12, scale=0.5))
        self.assert_same_logits_in_any_batch(f"mpw:{weights}")

    def test_each_env_plays_exactly_the_requested_number_of_episodes(self) -> None:
        result = evaluate("uniform", "--envs", "50", "--episodes-per-env", "3", csv_path=self.dir / "e.csv")
        self.assertEqual(result["episodes"], 150)
        rows = episodes(self.dir / "e.csv")
        for env in range(50):
            mine = sorted(int(r["episode"]) for r in rows if int(r["env"]) == env)
            self.assertEqual(mine, [0, 1, 2], f"env {env}")
        self.assertTrue(all(r["truncated"] == "0" for r in rows))

    def test_a_seed_reproduces_its_episodes_and_another_seed_does_not(self) -> None:
        evaluate("uniform", "--envs", "64", "--seed", "3", csv_path=self.dir / "a.csv")
        evaluate("uniform", "--envs", "64", "--seed", "3", csv_path=self.dir / "b.csv")
        evaluate("uniform", "--envs", "64", "--seed", "4", csv_path=self.dir / "c.csv")
        self.assertEqual((self.dir / "a.csv").read_bytes(), (self.dir / "b.csv").read_bytes())
        self.assertNotEqual((self.dir / "a.csv").read_bytes(), (self.dir / "c.csv").read_bytes())

    def test_an_episode_at_the_step_cap_is_flagged_and_its_env_stops(self) -> None:
        result = evaluate("uniform", "--envs", "16", "--episodes-per-env", "4", "--max-steps", "5",
                          csv_path=self.dir / "t.csv")
        self.assertEqual(result["episodes"], 16)
        self.assertEqual(result["truncated"], 16)
        rows = episodes(self.dir / "t.csv")
        self.assertTrue(all(r["steps"] == "5" and r["episode"] == "0" for r in rows))

    def test_stop_after_counts_every_episode_completed_by_the_last_step(self) -> None:
        result = evaluate("uniform", "--envs", "64", "--stop-after", "100", csv_path=self.dir / "s.csv")
        self.assertEqual(result["protocol"], "stop_after")
        self.assertGreaterEqual(result["episodes"], 100)
        self.assertLess(result["episodes"], 100 + 64)
        self.assertEqual(len(episodes(self.dir / "s.csv")), result["episodes"])

    def test_uniform_play_scores_like_a_random_policy(self) -> None:
        result = evaluate("uniform", "--envs", "512", "--seed", "9")
        self.assertEqual(result["episodes"], 512)
        self.assertLess(result["score_mean"], 3.0)  # a random paddle rarely returns the ball
        self.assertGreater(result["frames_mean"], 300.0)  # six balls, each falling at least once

    def assert_unscorable(self, policy: str) -> None:
        done = subprocess.run([str(EVAL), "--policy", policy, "--envs", "16", "--seed", "3", "--ini-dir",
                               str(INI_DIR)], cwd=REPO, capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, NONFINITE_EXIT, done.stderr)
        report = json.loads(done.stdout)
        self.assertEqual(report["error"], "nonfinite_logits")
        self.assertNotIn("score_mean", report)
        self.assertEqual(report["env_step"], 0)  # every env sees a non-finite logit on its first decision

    def test_a_pufferlib_policy_with_a_nan_weight_is_unscorable(self) -> None:
        weights = bytearray(random_floats(PUFFER_FLOATS, 4, 0.1))
        weights[-4:] = struct.pack("<f", float("nan"))  # the last decoder bias
        nan = self.dir / "nan.bin"
        nan.write_bytes(bytes(weights))
        self.assert_unscorable(f"puffer:{nan}")

    @unittest.skipUnless(sys.platform == "darwin" and METALPUFFER.exists(), "needs macOS and a built metalpuffer")
    def test_a_metalpuffer_policy_with_an_infinite_weight_is_unscorable(self) -> None:
        mpw, inf = train_mpw(self.dir), self.dir / "inf.mpw"
        data = bytearray(mpw.read_bytes())
        data[MPW_HEADER_BYTES:MPW_HEADER_BYTES + 4] = struct.pack("<f", float("inf"))  # an observation mean
        inf.write_bytes(bytes(data))
        self.assert_unscorable(f"mpw:{inf}")

    def test_a_checkpoint_of_the_wrong_size_is_rejected(self) -> None:
        bad = self.dir / "bad.bin"
        bad.write_bytes(bytes(4 * (PUFFER_FLOATS - 8)))
        done = subprocess.run([str(EVAL), "--policy", f"puffer:{bad}", "--ini-dir", str(INI_DIR)], cwd=REPO,
                              capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("needs 16192 floats", done.stderr)

    def test_an_unknown_policy_spec_is_rejected(self) -> None:
        done = subprocess.run([str(EVAL), "--policy", "torch:x", "--ini-dir", str(INI_DIR)], cwd=REPO,
                              capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("unknown policy", done.stderr)


if __name__ == "__main__":
    unittest.main()
