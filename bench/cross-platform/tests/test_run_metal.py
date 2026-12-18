"""End-to-end test of the Metal runner on a tiny job: real training, checkpoints, conversion and evaluation.

macOS only; needs ./metalpuffer and make -C bench/cross-platform eval. About 20 seconds.
Run from the repository root: python3 bench/cross-platform/tests/test_run_metal.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import evaluate, jobs, run_metal, session  # noqa: E402
from test_evaluate import BROKEN, STAND_IN, executable, touch, write_job  # noqa: E402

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
        self.assertGreater(rec["peak_footprint_bytes"], rec["max_rss_bytes"])  # Metal buffers are not resident set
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

    def test_every_checkpoint_s_file_time_is_recorded_when_the_run_ends_and_the_evaluation_uses_it(self) -> None:
        recorded = json.loads((self.run_dir / "job.json").read_text())[evaluate.TIMES_KEY]
        files = [p for p in self.run_dir.iterdir() if p.name == "ck" or evaluate.MP_PERIODIC.match(p.name)]
        self.assertEqual(recorded, {p.name: p.stat().st_mtime_ns for p in files})  # plan amendment 11
        self.assertEqual(recorded, self.out[evaluate.TIMES_KEY])
        self.assertEqual(self.evals["time_source"], "recorded")
        self.assertEqual([c["mtime"] for c in self.evals["checkpoints"]],
                         [recorded[c["file"]] / 1e9 for c in self.evals["checkpoints"]])

    def test_every_checkpoint_is_evaluated_and_the_final_one_twice(self) -> None:
        self.assertTrue(all("curve" in c for c in self.evals["checkpoints"]))
        curve = self.evals["checkpoints"][0]["curve"]
        self.assertEqual(curve["policy_kind"], "metalpuffer")
        self.assertEqual(curve["episodes"], self.tracks["eval"]["curve"]["envs"])
        final = self.evals["final_eval"]["result"]
        self.assertEqual(final["episodes"], self.tracks["eval"]["final"]["envs"])
        self.assertEqual(final["seed"], self.tracks["eval"]["final"]["seed"])


class ResumeTest(unittest.TestCase):
    """What --resume does with a session that stopped part-way (runner/session.py). Runs anywhere: nothing is
    trained."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.session = Path(self.tmp.name)
        self.run_dir = self.session / "trial-05"
        write_job(self.run_dir, "pufferlib", "trial-05", seed=5)
        for k in range(1, 11):  # the stand-in scores these 10, 20, ..., 100
            touch(self.run_dir / "checkpoints" / "breakout" / "trial-05" / f"{k * 10_000_000:016d}.bin", 1000.0 + k)
        self.tracks = jobs.load_tracks()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_only_a_run_without_its_job_record_is_trained_again(self) -> None:
        self.assertFalse(session.needs_training(self.run_dir))
        self.assertTrue(session.needs_training(self.session / "trial-06"))

    def test_a_trial_that_trained_but_was_never_evaluated_is_evaluated_and_pruned(self) -> None:
        evals = session.finish_trial(self.run_dir, self.tracks, workers=2,
                                       evaluator=executable(self.session / "stand_in.py", STAND_IN))
        self.assertTrue((self.run_dir / "evals.json").exists())
        self.assertEqual(evaluate.first_crossing(evals, evals["tuning_threshold"])["steps"], 50_000_000)
        left = sorted(p.name for p in (self.run_dir / "checkpoints" / "breakout" / "trial-05").iterdir())
        self.assertEqual(left, [f"{50_000_000:016d}.bin", f"{100_000_000:016d}.bin"])

    def test_a_trial_already_evaluated_is_not_evaluated_again(self) -> None:
        session.finish_trial(self.run_dir, self.tracks, workers=2,
                               evaluator=executable(self.session / "stand_in.py", STAND_IN))
        before = (self.run_dir / "evals.json").read_bytes()
        session.finish_trial(self.run_dir, self.tracks, workers=2,
                               evaluator=executable(self.session / "broken.py", BROKEN))  # would raise if run
        self.assertEqual((self.run_dir / "evals.json").read_bytes(), before)

    def test_each_resume_is_recorded_with_the_code_and_binaries_it_ran(self) -> None:
        (self.session / "session.json").write_text(json.dumps({"phase": "tuning", "order": ["trial-05"]}))
        state = {"git": {"commit": "abc"}, "binary_sha256": "b1", "evaluator_sha256": "e1"}
        session.record_resume(self.session, state)
        session.record_resume(self.session, dict(state, evaluator_sha256="e2"))
        recorded = json.loads((self.session / "session.json").read_text())
        self.assertEqual(recorded["order"], ["trial-05"])
        self.assertEqual([r["evaluator_sha256"] for r in recorded["resumes"]], ["e1", "e2"])
        self.assertTrue(all("utc" in r for r in recorded["resumes"]))


class SizesPhaseTest(unittest.TestCase):
    def test_the_dry_run_lists_the_size_sweep_in_its_shuffled_order(self) -> None:
        script = Path(run_metal.__file__)
        done = subprocess.run([sys.executable, str(script), "--phase", "sizes", "--dry-run"], capture_output=True,
                              text=True, check=True)
        lines = done.stdout.splitlines()
        self.assertEqual([line.split()[0] for line in lines],
                         [j.job_id for j in jobs.sizes_jobs(jobs.load_tracks(), "metalpuffer")])
        for line in lines:
            hidden = line.split()[0].split("-")[1][1:]
            self.assertIn(f" --hidden {int(hidden)} ", line)
            self.assertNotIn("--save", line)


if __name__ == "__main__":
    unittest.main()
