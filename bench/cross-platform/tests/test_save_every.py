"""Integration tests for metalpuffer's --save-every option (periodic checkpoints for time-to-threshold runs).

Run from the repository root after `make`: python3 -m unittest bench/cross-platform/tests/test_save_every.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "metalpuffer"
PLUGIN = ROOT / "examples" / "puffer_breakout.metal"
NUM_ENVS = 256
BPTT = 16
STEPS_PER_ITER = NUM_ENVS * BPTT
ITERS = 6


def train(save: Path | None, extra: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [str(BINARY), "--env-metal", str(PLUGIN), "--num-envs", str(NUM_ENVS), "--bptt", str(BPTT),
           "--minibatches", "2", "--total-steps", str(STEPS_PER_ITER * ITERS), "--no-tui", "--seed", "3"]
    if save is not None:
        cmd += ["--save", str(save)]
    return subprocess.run(cmd + extra, cwd=ROOT, capture_output=True, text=True, timeout=300)


@unittest.skipUnless(sys.platform == "darwin" and BINARY.exists(), "needs macOS and a built metalpuffer")
class SaveEveryTest(unittest.TestCase):
    def test_saves_a_checkpoint_every_n_iterations_named_by_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "ck"
            run = train(base, ["--save-every", "2"])
            self.assertEqual(run.returncode, 0, run.stderr)
            names = sorted(p.name for p in Path(tmp).iterdir())
            expected = [f"ck.{STEPS_PER_ITER * i:012d}" for i in (2, 4, 6)]
            self.assertEqual(names, sorted(["ck"] + expected))

    def test_writes_no_periodic_checkpoints_without_the_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = train(Path(tmp) / "ck", [])
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["ck"])

    def test_periodic_checkpoint_converts_to_the_inference_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "ck"
            self.assertEqual(train(base, ["--save-every", "3"]).returncode, 0)
            ckpt = Path(tmp) / f"ck.{STEPS_PER_ITER * 3:012d}"
            out = Path(tmp) / "policy.mpw"
            conv = subprocess.run([str(BINARY), "--convert", str(ckpt), str(out)], cwd=ROOT,
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(conv.returncode, 0, conv.stderr + conv.stdout)
            self.assertGreater(out.stat().st_size, 0)

    def test_periodic_checkpoint_equals_a_run_stopped_at_that_step(self) -> None:
        # With a constant learning rate, the checkpoint saved after 2 of 6 iterations must hold exactly the weights of
        # a 2-iteration run, not those of a later iteration still in flight. Relies on training being deterministic.
        with tempfile.TemporaryDirectory() as tmp:
            long_run = train(Path(tmp) / "long", ["--save-every", "2", "--no-anneal"])
            self.assertEqual(long_run.returncode, 0, long_run.stderr)
            for iters in (2, 4):
                short = Path(tmp) / f"short{iters}"
                cmd = [str(BINARY), "--env-metal", str(PLUGIN), "--num-envs", str(NUM_ENVS), "--bptt", str(BPTT),
                       "--minibatches", "2", "--total-steps", str(STEPS_PER_ITER * iters), "--no-tui", "--seed", "3",
                       "--no-anneal", "--save", str(short)]
                self.assertEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=300).returncode, 0)
                periodic = Path(tmp) / f"long.{STEPS_PER_ITER * iters:012d}"
                self.assertEqual(periodic.read_bytes(), short.read_bytes(), f"after {iters} iterations")

    def test_save_every_without_save_path_is_rejected(self) -> None:
        run = train(None, ["--save-every", "2"])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("--save-every", run.stderr + run.stdout)

    def test_save_every_zero_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = train(Path(tmp) / "ck", ["--save-every", "0"])
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("--save-every", run.stderr + run.stdout)


if __name__ == "__main__":
    unittest.main()
