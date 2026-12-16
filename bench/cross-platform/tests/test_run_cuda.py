"""Tests for runner/run_cuda.py without a GPU: every planned PufferLib command is checked against the vendored ini
files, and the run path is exercised with a stand-in `puffer` and a stand-in `nvidia-smi`.

The stand-in follows PufferLib's command-line contract as pufferl.cu implements it: `train` with --section.key=value
arguments, the budget floored to whole rollouts, checkpoints at <checkpoint_dir>/breakout/<run_id>/<step>.bin every
interval and at the end, and the resolved configuration in <log_dir>/breakout/<run_id>.ini.

Run from the repository root: python3 bench/cross-platform/tests/test_run_cuda.py
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import envinfo, jobs, run_cuda, search, upstream  # noqa: E402
from test_evaluate import touch, write_job  # noqa: E402
from test_gpusampler import FAKE_SMI  # noqa: E402
from test_native_eval_runner import STAND_IN  # noqa: E402

VENDORED_CONFIG = run_cuda.XP / "reference" / "pufferlib" / "config"
FAKE_PUFFER = """#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
assert args[0] == "train", args
kv = {}
for a in args[1:]:
    if a == "--headless":
        kv["base.headless"] = "true"
        continue
    k, v = a[2:].split("=", 1)
    kv[k.replace("-", "_")] = v
batch = int(kv.get("vec.total_agents", 4096)) * int(kv.get("train.horizon", 32))
epochs = int(float(kv["train.total_timesteps"])) // batch
interval = int(float(kv["base.checkpoint_interval"]))
ck = os.path.join(kv["base.checkpoint_dir"], "breakout", kv["base.run_id"])
os.makedirs(ck, exist_ok=True)
for e in range(epochs):
    if e == epochs - 1 or (e + 1) % interval == 0:
        open(os.path.join(ck, f"{(e + 1) * batch:016d}.bin"), "wb").write(b"\\0" * 64)
drift = os.environ.get("FAKE_PUFFER_DRIFT")
if drift:
    k, v = drift.split("=")
    kv[k] = v
sections = {}
for k, v in kv.items():
    s, _, n = k.rpartition(".")
    sections.setdefault(s, {})[n] = v
log_dir = os.path.join(kv["base.log_dir"], "breakout")
os.makedirs(log_dir, exist_ok=True)
with open(os.path.join(log_dir, kv["base.run_id"] + ".ini"), "w") as f:
    f.write("# PufferLib log v1\\n")
    for s, items in sections.items():
        f.write(f"\\n[{s}]\\n" + "".join(f"{n} = {v}\\n" for n, v in items.items()))
    f.write("\\n[metrics]\\nagent_steps = 0\\n")
print("trained", epochs, "epochs")
"""


def executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class DryRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tracks, self.space = jobs.load_tracks(), search.load_space()

    def test_every_tuning_trial_uses_only_keys_pufferlib_declares(self) -> None:
        trials = jobs.tuning_jobs(self.tracks, self.space, "pufferlib")
        self.assertEqual(len(trials), 24)
        for job in trials:
            cmd = jobs.command(self.tracks, job, "./puffer", Path("/run"))
            jobs.check_pufferlib_overrides(cmd, VENDORED_CONFIG)  # raises on a key PufferLib would ignore

    def test_the_dry_run_lists_every_planned_command(self) -> None:
        lines = run_cuda.dry_run(self.tracks, self.space, tuned=None)
        tuning = [line for line in lines if line.startswith("tuning ")]
        self.assertEqual(len(tuning), 24)
        self.assertTrue(all("./puffer train --headless" in line for line in tuning))
        confirmatory = [line for line in lines if line.startswith("confirmatory ")]
        self.assertEqual(len(confirmatory), 2 * 30 + 10)  # Track A and defaults; the tuned arm needs selection
        self.assertTrue(any("tuned arm" in line for line in lines))
        sizes = [line for line in lines if line.startswith("sizes ")]
        self.assertEqual(len(sizes), 12)
        self.assertTrue(all("--policy.hidden_size=" in line for line in sizes))

    def test_the_size_sweep_runs_after_the_confirmatory_block_and_before_the_archive(self) -> None:
        stages = list(run_cuda.STAGES)
        self.assertLess(stages.index("confirmatory"), stages.index("sizes"))
        self.assertLess(stages.index("sizes"), stages.index("archive"))


class RunJobTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.checkout = root / "pufferlib"
        shutil.copytree(VENDORED_CONFIG, self.checkout / "config")
        executable(self.checkout / "puffer", FAKE_PUFFER)
        self.smi = str(executable(root / "nvidia-smi", FAKE_SMI))
        self.session = root / "session"
        self.session.mkdir()
        batch = 4096 * 32
        self.tracks = {**jobs.load_tracks(), "budget_steps": 3 * batch, "checkpoint_every_steps": batch}
        self.job = jobs.Job(job_id="defaults-s101", kind="defaults", engine="pufferlib", seed=101,
                            config_args=(), batch=batch, checkpoints=True, wall_limit_s=60.0,
                            policy={"hidden_size": 32, "num_layers": 4})
        self.old_drift = os.environ.pop("FAKE_PUFFER_DRIFT", None)

    def tearDown(self) -> None:
        os.environ.pop("FAKE_PUFFER_DRIFT", None)
        if self.old_drift is not None:
            os.environ["FAKE_PUFFER_DRIFT"] = self.old_drift
        self.tmp.cleanup()

    def run_job(self, job: jobs.Job) -> dict:
        return run_cuda.run_pufferlib_job(job, self.tracks, self.session, self.checkout, ["timestamp", "power.draw"],
                                          nvidia_smi=self.smi)

    def test_a_run_is_measured_sampled_and_its_resolved_configuration_checked(self) -> None:
        out = self.run_job(self.job)
        run_dir = self.session / "defaults-s101"
        self.assertEqual(out["record"]["returncode"], 0)
        self.assertEqual(out["resolved_config"]["mismatches"], [])
        self.assertEqual(json.loads((run_dir / "job.json").read_text())["command"][:3],
                         ["./puffer", "train", "--headless"])
        checkpoints = sorted(p.name for p in (run_dir / "checkpoints" / "breakout" / "defaults-s101").iterdir())
        self.assertEqual(len(checkpoints), 3)
        self.assertTrue((run_dir / "gpu.csv").read_text().count("\n") >= 3)
        self.assertTrue((run_dir / "gpu_apps.csv").exists())

    def test_a_run_that_resolved_a_different_configuration_stops_the_session(self) -> None:
        os.environ["FAKE_PUFFER_DRIFT"] = "train.total_timesteps=1"
        with self.assertRaisesRegex(SystemExit, "train.total_timesteps"):
            self.run_job(self.job)
        recorded = json.loads((self.session / "defaults-s101" / "job.json").read_text())
        self.assertEqual(recorded["resolved_config"]["mismatches"],
                         [f"train.total_timesteps: asked {self.tracks['budget_steps']}, ran 1"])

    def test_a_key_pufferlib_does_not_declare_is_refused_before_anything_runs(self) -> None:
        with self.assertRaisesRegex(ValueError, "horizn"):
            self.run_job(replace(self.job, config_args=("--train.horizn=64",)))
        self.assertFalse((self.session / "defaults-s101" / "job.json").exists())


class StartSessionTest(unittest.TestCase):
    def test_a_new_session_keeps_copies_and_hashes_of_its_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "cuda-x"
            run_cuda.start_session(session, ["--stages", "doctor"])
            state = json.loads((session / "session.json").read_text())
            for name in ("tracks.json", "search_space.json"):
                committed = run_cuda.XP / "configs" / name
                self.assertEqual((session / name).read_bytes(), committed.read_bytes())
                self.assertEqual(state["configs"][name], envinfo.sha256_file(committed))
            self.assertEqual((state["engine"], state["pin"], state["stages"]), ("pufferlib", upstream.pin(), {}))
            self.assertEqual(state["argv"], ["--stages", "doctor"])


class NativeStageTest(unittest.TestCase):
    """Amendment 5 on the CUDA machine: the final checkpoint of every confirmatory Track C run, played in breakout.cu
    by the parity harness (here a stand-in that reports what it was asked)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.confirmatory = root / "confirmatory"
        for kind in ("track_a", "defaults", "tuned"):
            run = self.confirmatory / f"{kind}-s101"
            write_job(run, "pufferlib", run.name)
            recorded = json.loads((run / "job.json").read_text())
            (run / "job.json").write_text(json.dumps({**recorded, "job": {**recorded["job"], "kind": kind}}))
            if kind != "track_a":  # Track A keeps no checkpoints
                touch(run / "checkpoints" / "breakout" / run.name / f"{2_097_152:016d}.bin", 2000.0)
        self.harness = executable(root / "harness", STAND_IN)
        (root / "harness.json").write_text(json.dumps({"ref": 10.0, "nat": 11.0, "exit": 0, "diverged": []}))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_every_track_c_run_is_played_once_and_a_resumed_stage_skips_what_it_played(self) -> None:
        tracks = jobs.load_tracks()
        first = run_cuda.play_native(self.confirmatory, tracks, self.harness, workers=2)
        self.assertEqual(sorted(first["played"]), ["defaults-s101", "tuned-s101"])
        self.assertEqual(first["harness_sha256"], envinfo.sha256_file(self.harness))
        for name in ("defaults-s101", "tuned-s101"):
            native = json.loads((self.confirmatory / name / "native.json").read_text())
            self.assertEqual((native["engine"], native["checkpoint"]["steps"]), ("pufferlib", 2_097_152))
        self.assertFalse((self.confirmatory / "track_a-s101" / "native.json").exists())
        self.assertEqual(run_cuda.play_native(self.confirmatory, tracks, self.harness, workers=2)["played"], [])

    def test_native_play_follows_the_confirmatory_runs_and_comes_before_the_size_sweep(self) -> None:
        stages = list(run_cuda.STAGES)
        self.assertEqual(stages.index("native"), stages.index("confirmatory") + 1)
        self.assertLess(stages.index("native"), stages.index("sizes"))

    def test_the_dry_run_names_the_native_stage(self) -> None:
        lines = run_cuda.dry_run(jobs.load_tracks(), search.load_space(), tuned=None)
        native = [line for line in lines if line.startswith("native ")]
        self.assertEqual(len(native), 1)
        self.assertIn("breakout_parity_cuda_fma --mode native", native[0])


if __name__ == "__main__":
    unittest.main()
