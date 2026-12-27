"""Exercise the installed CLI with a fresh training run and two checkpoint loads."""

import hashlib
import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CheckpointRoundTrip(unittest.TestCase):
    def invoke(self, *args):
        env = {key: value for key, value in os.environ.items() if not key.startswith("MP_")}
        run = subprocess.run(
            [ROOT / "metalpuffer", "--env", "squared", "--seed", "137", *args],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        )
        output = run.stdout + run.stderr
        self.assertEqual(run.returncode, 0, output[-1500:])
        return output

    def test_train_save_and_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "squared.ckpt"
            output = self.invoke(
                "--num-envs", "64", "--bptt", "8", "--total-steps", "4096", "--layers", "1",
                "--hidden", "32", "--minibatches", "2", "--no-tui", "--save", checkpoint,
            )
            self.assertIn("NaNs=NO", output)
            self.assertGreater(checkpoint.stat().st_size, 0)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

            replays = []
            for i, args in enumerate((("--eval", checkpoint), ("--load", checkpoint, "--eval"))):
                replay = Path(folder) / f"run-{i}.json"
                self.invoke(
                    *args, "--num-envs", "16", "--episodes", "16",
                    "--deterministic", "--record-eval", replay,
                )
                data = json.loads(replay.read_text())
                self.assertEqual(data["env"], "squared")
                for name in ("best", "worst"):
                    episode = data[name]
                    self.assertGreater(episode["length"], 0)
                    self.assertEqual(len(episode["steps"]), episode["length"])
                    self.assertTrue(math.isfinite(episode["total_return"]))
                replays.append(hashlib.sha256(replay.read_bytes()).hexdigest())
                self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), digest)
            self.assertEqual(replays[0], replays[1])


if __name__ == "__main__":
    unittest.main()
