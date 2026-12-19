"""Tests for runner/run_cuda.py without a GPU: every planned PufferLib command is checked against the vendored ini
files, and the run path is exercised with a stand-in `puffer` and a stand-in `nvidia-smi`.

The stand-in follows PufferLib's command-line contract as pufferl.cu implements it: `train` with --section.key=value
arguments, the budget floored to whole rollouts, checkpoints at <checkpoint_dir>/breakout/<run_id>/<step>.bin every
interval and at the end, and the resolved configuration in <log_dir>/breakout/<run_id>.ini.

Run from the repository root: python3 bench/cross-platform/tests/test_run_cuda.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import envinfo, evaluate, jobs, run_cuda, search, sums, upstream  # noqa: E402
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
abort = os.environ.get("FAKE_PUFFER_ABORT", "")
if abort == "all" or kv["base.run_id"] in abort.split(","):
    # PufferLib 64e4570 with --sweep.downsample above 64: an assertion after training, before the run log
    sys.stderr.write("puffer: src/pufferl.cu:3214: run_train: Assertion `points >= 1 && ...' failed.\\n")
    sys.stderr.flush()
    # SIGABRT from a C program, as PufferLib's: os.abort() would crash the Python app itself, and macOS shows a
    # crash dialog for each one
    os.execv(os.environ["FAKE_PUFFER_ABORT_BIN"], ["abort_now"])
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
    f.write("\\n[metrics]\\n")
    if not os.environ.get("FAKE_PUFFER_NO_CLOCK"):
        steps = epochs * batch
        f.write(f"agent_steps = {steps // 2},{steps}\\nuptime = 0.5,1\\n")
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

    def test_the_dry_run_lists_each_stages_canaries_before_its_runs(self) -> None:
        lines = run_cuda.dry_run(self.tracks, self.space, tuned=None)
        canaries = [line.split()[:3] for line in lines if line.startswith("canary ")]
        self.assertEqual([c[:2] for c in canaries], [["canary", "tuning"], *[["canary", "confirmatory"]] * 3,
                                                     ["canary", "sizes"]])
        self.assertTrue(all(c[2].startswith("canary-") for c in canaries))
        for stage in ("tuning", "confirmatory", "sizes"):
            first_canary = next(i for i, line in enumerate(lines) if line.startswith(f"canary {stage} "))
            first_run = next(i for i, line in enumerate(lines) if line.startswith(f"{stage} "))
            self.assertLess(first_canary, first_run)
        self.assertTrue(all(f"--train.total_timesteps={self.tracks['budget_steps']}" not in line
                            for line in lines if line.startswith("canary ")))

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

    def test_every_checkpoint_s_file_time_is_recorded_when_the_run_ends(self) -> None:
        out = self.run_job(self.job)
        run_dir = self.session / "defaults-s101"
        files = sorted((run_dir / "checkpoints" / "breakout" / "defaults-s101").iterdir())
        written = {f"checkpoints/breakout/defaults-s101/{p.name}": p.stat().st_mtime_ns for p in files}
        self.assertEqual(len(written), 3)
        self.assertEqual(out[evaluate.TIMES_KEY], written)  # plan amendment 11: read here, before any copy
        self.assertEqual(json.loads((run_dir / "job.json").read_text())["checkpoint_times"], written)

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


class ParityStageTest(unittest.TestCase):
    """The parity stage: Breakout's battery is the gate; Admiral's is reported and gates nothing (the benchmark does
    not train Admiral). The builds and batteries are stand-ins that write the report a battery would."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.session = Path(self.tmp.name)
        self.state = {"stages": {"doctor": {"library_path": []}, "build": {}}}
        self.args = argparse.Namespace(nvcc_arch="native", continue_without_parity=False)
        self.ran: list[str] = []

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def stage(self, breakout_exact: bool = True, admiral_build: int = 0, admiral_exact: bool = True,
              admiral_error: OSError | None = None) -> dict:
        def run(cmd: list[str], **_: object) -> subprocess.CompletedProcess:
            script = Path(cmd[1]).name
            self.ran.append(script)
            if script == "build_admiral_parity.sh":
                if admiral_error is not None:
                    raise admiral_error
                return subprocess.CompletedProcess(cmd, admiral_build)
            if script not in ("run_breakout_parity.py", "run_admiral_parity.py"):
                return subprocess.CompletedProcess(cmd, 0)
            exact = breakout_exact if script == "run_breakout_parity.py" else admiral_exact
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True)
            summary = {"matched_all_exact": exact, "failed": [] if exact else ["lockstep_matched_random"]}
            (out / "parity_report.json").write_text(json.dumps({"summary": summary}))
            return subprocess.CompletedProcess(cmd, 0 if exact else 1)

        with mock.patch.object(run_cuda.subprocess, "run", run), contextlib.redirect_stdout(io.StringIO()):
            return run_cuda.stage_parity(self.session, self.args, self.state)

    def test_a_failed_admiral_battery_is_recorded_and_the_session_goes_on(self) -> None:
        result = self.stage(admiral_exact=False)
        self.assertTrue(result["passed"])
        self.assertEqual(result["admiral"]["status"], "failed")
        self.assertEqual(result["admiral"]["summary"]["failed"], ["lockstep_matched_random"])
        self.assertTrue((self.session / result["admiral"]["report"]).exists())

    def test_a_passing_admiral_battery_is_recorded(self) -> None:
        result = self.stage()
        self.assertEqual((result["passed"], result["admiral"]["status"]), (True, "passed"))
        self.assertEqual(self.ran, ["build_parity.sh", "run_breakout_parity.py", "build_admiral_parity.sh",
                                    "run_admiral_parity.py"])

    def test_an_admiral_build_failure_is_recorded_and_its_battery_skipped(self) -> None:
        result = self.stage(admiral_build=2)
        self.assertEqual(result["admiral"], {"status": "build_failed", "exit": 2, "log": "parity-admiral.log"})
        self.assertNotIn("run_admiral_parity.py", self.ran)

    def test_an_admiral_build_that_cannot_start_is_recorded(self) -> None:
        result = self.stage(admiral_error=FileNotFoundError("bash"))
        self.assertTrue(result["passed"])
        self.assertEqual(result["admiral"]["status"], "error")

    def test_the_breakout_gate_still_stops_the_session_before_admiral(self) -> None:
        with self.assertRaisesRegex(SystemExit, "parity gate failed"):
            self.stage(breakout_exact=False)
        self.assertEqual(self.ran, ["build_parity.sh", "run_breakout_parity.py"])

    def test_the_dry_run_lists_the_admiral_battery_as_reported_not_a_gate(self) -> None:
        lines = run_cuda.dry_run(jobs.load_tracks(), search.load_space(), tuned=None)
        gate = [line for line in lines if line.startswith("parity gate:")]
        reported = [line for line in lines if line.startswith("parity reported, not a gate:")]
        self.assertEqual(len(gate), 2)
        self.assertFalse(any("admiral_parity" in Path(part).name for line in gate for part in line.split()))
        self.assertTrue(any("run_admiral_parity.py --backend cuda" in line for line in reported))
        runs = [line for line in reported if " admiral run " in line]
        self.assertEqual(len(runs), len(run_cuda.admiral_dry_run()))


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


class ArchiveStageTest(unittest.TestCase):
    """Plan amendment 11: the archive stage seals every file's modification time with its checksum, and the copy it
    prints keeps those times. The Mac's rsync, which it printed before, truncated them to whole seconds."""

    CHECKPOINT_BYTES = 128 << 20  # an eighth of a GiB, so that the printed size is not zero

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = Path(self.tmp.name) / "cuda" / "cuda-x"
        run = self.session / "confirmatory" / "defaults-s101"
        write_job(run, "pufferlib", "defaults-s101")
        checkpoint = run / "checkpoints" / "breakout" / "defaults-s101" / f"{2_097_152:016d}.bin"
        checkpoint.parent.mkdir(parents=True)
        with checkpoint.open("wb") as f:
            f.truncate(self.CHECKPOINT_BYTES)  # sparse: the size without the bytes
        os.utime(checkpoint, ns=(1_766_012_345_678_901_234, 1_766_012_345_678_901_234))

    def stage(self) -> tuple[dict, list[str]]:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            result = run_cuda.stage_archive(self.session, argparse.Namespace(), {"stages": {}})
        return result, printed.getvalue().splitlines()

    def test_the_printed_copy_goes_through_tar_which_keeps_sub_second_file_times(self) -> None:
        _, printed = self.stage()
        parent = self.session.parent
        self.assertEqual(printed, [
            "Copy to the Mac (bench/cross-platform/runs/cuda/), then run verify.py there:",
            f"  scp <gpu-host>:{parent / 'cuda-x-records.tar.gz'} .",
            f'  ssh <gpu-host> "tar --format=pax -C {parent} -cf - cuda-x" | tar -xpf -   # checkpoints, about 0.1 GiB'
            "; keeps sub-second file times, which the Mac's rsync does not"])

    def test_the_seal_and_the_records_carry_every_file_s_time(self) -> None:
        result, _ = self.stage()
        self.assertEqual((sums.check_sums(self.session), sums.check_times(self.session)), ([], []))
        checkpoint = f"confirmatory/defaults-s101/checkpoints/breakout/defaults-s101/{2_097_152:016d}.bin"
        self.assertEqual(sums.read_times(self.session)[checkpoint], 1_766_012_345_678_901_234)
        with tarfile.open(self.session.parent / result["records"]) as tar:
            names = tar.getnames()
        self.assertTrue({"cuda-x/MTIMES", "cuda-x/SHA256SUMS"} <= set(names), names)
        self.assertFalse(any(name.endswith(".bin") for name in names), names)  # the checkpoints travel separately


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


class PufferLibLogSettingTest(unittest.TestCase):
    """Amendment 9: PufferLib 64e4570 asserts sweep.downsample <= TRAIN_RESULT_MAX_POINTS (#define, 64, at
    src/pufferl.cu:2498) in run_train after training (:3214), before it writes the run log (:3275). A value above it
    costs every run its log."""

    PIN = "64e45702080a4fd60873ba0fbd0de6f08a16520b"  # a new pin must re-read the limit from its src/pufferl.cu
    TRAIN_RESULT_MAX_POINTS = 64

    def test_every_pufferlib_run_asks_for_a_log_the_pinned_commit_accepts(self) -> None:
        self.assertEqual(upstream.pin()["commit"], self.PIN)
        common = jobs.load_tracks()["pufferlib"]["common"]
        values = [int(a.split("=", 1)[1]) for a in common if a.startswith("--sweep.downsample=")]
        self.assertEqual(values, [64])  # the finest log PufferLib accepts: as close to the plan's 100 as it allows
        self.assertLessEqual(values[0], self.TRAIN_RESULT_MAX_POINTS)


FIELDS = ["timestamp", "power.draw"]


class CanaryTest(unittest.TestCase):
    """Amendment 9: before a stage's first run, one short run of each kind of job it will run must exit 0 and leave
    the run log the analysis reads; a measured run that leaves none is a result, recorded as it is."""

    @classmethod
    def setUpClass(cls) -> None:
        """The stand-in aborts through this C program, so the SIGABRT is a C program's, as PufferLib's is."""
        cls.abort_tmp = tempfile.TemporaryDirectory()
        source = Path(cls.abort_tmp.name) / "abort_now.c"
        source.write_text("#include <stdlib.h>\nint main(void) { abort(); }\n")
        cls.abort_bin = source.with_suffix("")
        built = subprocess.run(["cc", "-O2", str(source), "-o", str(cls.abort_bin)], capture_output=True, text=True)
        if built.returncode != 0:
            cls.abort_tmp.cleanup()
            raise RuntimeError(f"cc could not build the stand-in's abort program: {built.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.abort_tmp.cleanup()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        checkout = root / "pufferlib"
        shutil.copytree(VENDORED_CONFIG, checkout / "config")
        executable(checkout / "puffer", FAKE_PUFFER)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        executable(bin_dir / "nvidia-smi", FAKE_SMI)
        self.session = root / "session"
        self.out_dir = self.session / "confirmatory"
        self.batch = 4096 * 32
        self.tracks = {**jobs.load_tracks(), "budget_steps": 64 * self.batch, "checkpoint_every_steps": 16 * self.batch}
        defaults = jobs.Job(job_id="defaults-s101", kind="defaults", engine="pufferlib", seed=101, config_args=(),
                            batch=self.batch, checkpoints=True, wall_limit_s=60.0,
                            policy={"hidden_size": 32, "num_layers": 4})
        track_a = replace(defaults, job_id="track_a-s101", kind="track_a",
                          config_args=("--base.async=0", "--train.replay_ratio=1"), checkpoints=False)
        self.job_list = [defaults, track_a, replace(defaults, job_id="defaults-s102", seed=102)]
        environ = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_PUFFER_")}
        environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        environ["FAKE_PUFFER_ABORT_BIN"] = str(self.abort_bin)
        self.patches = [mock.patch.object(run_cuda, "CHECKOUT", checkout), mock.patch.object(run_cuda, "GAP_S", 0.0),
                        mock.patch.dict(os.environ, environ, clear=True)]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in reversed(self.patches):
            patch.stop()
        self.tmp.cleanup()

    def run_stage(self) -> list[dict]:
        with contextlib.redirect_stdout(io.StringIO()):
            return run_cuda._run_all(self.job_list, self.tracks, self.out_dir, FIELDS)

    def recorded(self, run_dir: Path) -> dict:
        return json.loads((run_dir / "job.json").read_text())

    @property
    def canaries(self) -> Path:
        return self.session / "canary" / "confirmatory"

    def test_one_canary_of_each_kind_runs_before_the_first_measured_run(self) -> None:
        canaries = self.run_stage()
        self.assertEqual([c["job_id"] for c in canaries], ["canary-defaults-s101", "canary-track_a-s101"])
        launched = {d.name: self.recorded(d)["record"]["launch_wall"]
                    for d in (*self.canaries.iterdir(), *self.out_dir.iterdir())}
        self.assertLess(max(launched[c["job_id"]] for c in canaries), min(launched[j.job_id] for j in self.job_list))
        for c in canaries:
            recorded = self.recorded(self.canaries / c["job_id"])
            self.assertEqual((recorded["record"]["returncode"], recorded["resolved_config"]["mismatches"]), (0, []))
            self.assertEqual(c["returncode"], 0)
        self.assertEqual(sorted(p.name for p in self.out_dir.iterdir()), sorted(j.job_id for j in self.job_list))

    def test_a_canary_runs_its_kinds_own_arguments_on_a_short_budget(self) -> None:
        self.run_stage()
        moved = ("--train.total_timesteps=", "--base.run_id=", "--base.checkpoint_dir=", "--base.log_dir=")
        canary = self.recorded(self.canaries / "canary-track_a-s101")["command"]
        measured = self.recorded(self.out_dir / "track_a-s101")["command"]
        self.assertEqual([a for a in canary if not a.startswith(moved)], [a for a in measured if not a.startswith(moved)])
        budget = run_cuda.CANARY_STEPS // self.batch * self.batch
        self.assertIn(f"--train.total_timesteps={budget}", canary)
        self.assertLess(budget, self.tracks["budget_steps"])

    def test_a_canary_that_leaves_no_run_log_stops_the_stage_before_any_measured_run(self) -> None:
        os.environ["FAKE_PUFFER_ABORT"] = "all"
        with self.assertRaisesRegex(SystemExit, r"canary canary-defaults-s101 failed \(.*no run log"):
            self.run_stage()
        self.assertEqual(self.recorded(self.canaries / "canary-defaults-s101")["record"]["returncode"], -6)
        self.assertFalse(any((self.out_dir / j.job_id / "job.json").exists() for j in self.job_list))

    def test_a_canary_whose_run_log_has_no_clock_stops_the_stage(self) -> None:
        os.environ["FAKE_PUFFER_NO_CLOCK"] = "1"
        with self.assertRaisesRegex(SystemExit, "no agent_steps.*no uptime"):
            self.run_stage()
        self.assertFalse(any((self.out_dir / j.job_id / "job.json").exists() for j in self.job_list))

    def test_a_measured_run_that_leaves_no_run_log_is_recorded_and_the_stage_goes_on(self) -> None:
        os.environ["FAKE_PUFFER_ABORT"] = "defaults-s101"
        self.run_stage()
        recorded = self.recorded(self.out_dir / "defaults-s101")
        self.assertEqual((recorded["record"]["returncode"], recorded["resolved_config"]["log"]), (-6, None))
        self.assertEqual(self.recorded(self.out_dir / "defaults-s102")["record"]["returncode"], 0)

    def test_no_canary_runs_when_every_run_of_the_stage_has_finished(self) -> None:
        for job in self.job_list:
            write_job(self.out_dir / job.job_id, "pufferlib", job.job_id)
        self.assertEqual(self.run_stage(), [])
        self.assertFalse(self.canaries.exists())


class TuningLimitTest(unittest.TestCase):
    """Amendment 10: a trial whose network is over select_tuned's limit cannot be chosen, so it is trained but not
    evaluated; it keeps its final checkpoint and a record that says why. A trial evaluated before the amendment keeps
    its evaluation."""

    STEPS = (1_048_576, 2_097_152, 3_145_728)

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name) / "trial-17"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def trial(self, policy: dict, evaluated: bool = False) -> None:
        ck = self.run_dir / "checkpoints" / "breakout" / "trial-17"
        ck.mkdir(parents=True)
        for steps in self.STEPS:
            (ck / f"{steps:016d}.bin").write_bytes(b"\0" * 64)
        job = {"job_id": "trial-17", "engine": "pufferlib", "seed": 17, "config_args": [], "batch": 1,
               "policy": policy}
        (self.run_dir / "job.json").write_text(json.dumps({"job": job, "record": {"launch_wall": 1000.0}}))
        if evaluated:
            (self.run_dir / "evals.json").write_text("{}")

    def finish(self) -> tuple[dict, mock.MagicMock]:
        with mock.patch.object(run_cuda, "finish_trial", return_value={"evaluated": True}) as evaluated:
            out = run_cuda.finish_cuda_trial(self.run_dir, jobs.load_tracks(), 1)
        return out, evaluated

    def kept(self) -> list[str]:
        return sorted(p.name for p in (self.run_dir / "checkpoints" / "breakout" / "trial-17").iterdir())

    def test_a_trial_over_the_limit_is_not_evaluated_and_keeps_only_its_final_checkpoint(self) -> None:
        self.trial({"hidden_size": 1024, "num_layers": 6})
        out, evaluated = self.finish()
        record = json.loads((self.run_dir / "not_scored.json").read_text())
        evaluated.assert_not_called()
        self.assertEqual(self.kept(), [f"{self.STEPS[-1]:016d}.bin"])
        self.assertIn("amendment 10", record["reason"])
        self.assertEqual([c["steps"] for c in record["checkpoints"]], list(self.STEPS))  # each with its hash
        self.assertEqual(out, record)

    def test_finishing_a_trial_over_the_limit_again_changes_nothing(self) -> None:
        self.trial({"hidden_size": 1024, "num_layers": 6})
        first, _ = self.finish()
        again, evaluated = self.finish()
        evaluated.assert_not_called()
        self.assertEqual(again, first)

    def test_a_trial_within_the_limit_is_evaluated_as_before(self) -> None:
        self.trial({"hidden_size": 128, "num_layers": 8})
        out, evaluated = self.finish()
        evaluated.assert_called_once()
        self.assertEqual(out, {"evaluated": True})
        self.assertFalse((self.run_dir / "not_scored.json").exists())
        self.assertEqual(len(self.kept()), len(self.STEPS))  # pruning is finish_trial's, as before

    def test_a_trial_evaluated_before_the_amendment_keeps_its_evaluation(self) -> None:
        self.trial({"hidden_size": 512, "num_layers": 5}, evaluated=True)
        _, evaluated = self.finish()
        evaluated.assert_called_once()
        self.assertFalse((self.run_dir / "not_scored.json").exists())


if __name__ == "__main__":
    unittest.main()
