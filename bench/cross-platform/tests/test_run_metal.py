"""End-to-end test of the Metal runner on a tiny job: real training, checkpoints, conversion and evaluation.

macOS only; needs ./metalpuffer and make -C bench/cross-platform eval. About 20 seconds.
Run from the repository root: python3 bench/cross-platform/tests/test_run_metal.py
"""

from __future__ import annotations

import json
import shutil
import sys
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import evaluate, jobs, run_metal  # noqa: E402

TINY_BUDGET = 1_048_576  # 16 iterations of MetalPuffer's default 4096 x 16 batch
TINY_CHECKPOINT_STEPS = 262_144  # every 4 iterations


@unittest.skipUnless(sys.platform == "darwin" and (run_metal.REPO / "metalpuffer").exists()
                     and evaluate.EVALUATOR.exists(), "needs macOS, ./metalpuffer and the evaluator")
class RunMetalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tracks = jobs.load_tracks()
        cls.tracks: dict = {**tracks, "budget_steps": TINY_BUDGET, "checkpoint_every_steps": TINY_CHECKPOINT_STEPS}
        cls.session = run_metal.XP / "runs" / f"test-{uuid.uuid4().hex[:8]}"
        cls.session.mkdir(parents=True)
        cls.job = jobs.Job(job_id="defaults-s3", kind="defaults", engine="metalpuffer", seed=3, config_args=(),
                           batch=4096 * 16, checkpoints=True, wall_limit_s=300.0)
        cls.out = run_metal.run_job(cls.job, cls.tracks, cls.session)
        cls.run_dir = cls.session / cls.job.job_id
        cls.evals = evaluate.evaluate_run(cls.run_dir, cls.tracks, workers=4)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.session)

    def test_the_run_ends_by_itself_and_is_measured(self) -> None:
        rec = self.out["record"]
        self.assertEqual(rec["returncode"], 0)
        self.assertIsNone(rec["killed_reason"])
        self.assertGreater(rec["max_rss_bytes"], 0)
        self.assertEqual(rec["cwd"], ".")
        self.assertIsNotNone(self.out["shaders"])

    def test_the_command_is_relative_to_the_repository(self) -> None:
        text = json.dumps(self.out)
        self.assertNotIn(str(Path.home()), text)
        self.assertEqual(self.out["command"][0], "./metalpuffer")

    def test_training_stops_exactly_at_the_budget(self) -> None:
        last = json.loads((self.run_dir / "train.jsonl").read_text().splitlines()[-1])
        self.assertEqual(last["steps"], TINY_BUDGET)

    def test_checkpoints_come_every_four_iterations_and_the_last_is_final(self) -> None:
        steps = [c["steps"] for c in self.evals["checkpoints"]]
        self.assertEqual(steps, [TINY_CHECKPOINT_STEPS * k for k in range(1, 5)])
        self.assertTrue(self.evals["checkpoints"][-1]["final"])
        launch = self.out["record"]["launch_wall"]
        times = [c["mtime"] - launch for c in self.evals["checkpoints"]]
        self.assertTrue(all(0 < t < self.out["record"]["wall_s"] + 1 for t in times))
        self.assertEqual(times, sorted(times))

    def test_every_checkpoint_is_evaluated_and_the_final_one_twice(self) -> None:
        self.assertTrue(all("curve" in c for c in self.evals["checkpoints"]))
        curve = self.evals["checkpoints"][0]["curve"]
        self.assertEqual(curve["policy_kind"], "metalpuffer")
        self.assertEqual(curve["episodes"], self.tracks["eval"]["curve"]["envs"])
        final = self.evals["final_eval"]["result"]
        self.assertEqual(final["episodes"], self.tracks["eval"]["final"]["envs"])
        self.assertEqual(final["seed"], self.tracks["eval"]["final"]["seed"])


if __name__ == "__main__":
    unittest.main()
