"""Integration tests for the MP_MPS_GEMM engine option (optimization/PLAN.md, change 1).

Apple's fp16 MPS GEMM slows down by 2.3-3.8 times once a product has more than 32,768 rows (optimization/README.md),
so the option takes the MPS path only for minibatches of at most 32,768 samples.

Run from the repository root after `make`: python3 bench/cross-platform/tests/test_mps_gemm.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "metalpuffer"
PLUGIN = ROOT / "examples" / "puffer_breakout.metal"
NUM_ENVS = 4096
BPTT = 32
BATCH = NUM_ENVS * BPTT  # 131,072 samples per iteration
TAKEN = "MP_MPS_GEMM: fp16 training products in MPS"
DECLINED = "keeping the SIMD-group kernels"


def train(save: Path, minibatch_samples: int, mps: bool) -> subprocess.CompletedProcess[str]:
    """Two iterations of a small fp16 MinGRU, with or without the option, saving the final weights."""
    cmd = [str(BINARY), "--env-metal", str(PLUGIN), "--arch", "mingru", "--hidden", "32", "--layers", "2",
           "--num-envs", str(NUM_ENVS), "--bptt", str(BPTT), "--minibatches", str(BATCH // minibatch_samples),
           "--epochs", "1", "--total-steps", str(2 * BATCH), "--no-tui", "--seed", "5", "--save", str(save)]
    env = {k: v for k, v in os.environ.items() if k != "MP_MPS_GEMM"}
    if mps:
        env["MP_MPS_GEMM"] = "1"
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


@unittest.skipUnless(sys.platform == "darwin" and BINARY.exists(), "needs macOS and a built metalpuffer")
class MpsGemmTest(unittest.TestCase):
    def pair(self, minibatch_samples: int) -> tuple[bytes, bytes, str]:
        with tempfile.TemporaryDirectory() as tmp:
            default = train(Path(tmp) / "default", minibatch_samples, mps=False)
            option = train(Path(tmp) / "option", minibatch_samples, mps=True)
            for run in (default, option):
                self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
            return (Path(tmp, "default").read_bytes(), Path(tmp, "option").read_bytes(),
                    option.stdout + option.stderr)

    def test_minibatches_over_32768_samples_keep_the_default_computation(self) -> None:
        default, option, log = self.pair(65536)
        self.assertIn(DECLINED, log)
        self.assertNotIn(TAKEN, log)
        self.assertEqual(default, option)

    def test_minibatches_of_32768_samples_take_the_mps_path(self) -> None:
        default, option, log = self.pair(32768)
        self.assertIn(TAKEN, log)
        self.assertNotEqual(default, option)


if __name__ == "__main__":
    unittest.main()
