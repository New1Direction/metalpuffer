"""Tests for verify.py on synthetic sessions: checksums, the planned jobs and their commands, launch order, the CUDA
session's provenance, and re-evaluation with a stand-in evaluator.

Run from the repository root: python3 bench/cross-platform/tests/test_verify.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify  # noqa: E402
from runner import jobs, search, session, upstream  # noqa: E402
from test_evaluate import STAND_IN, executable, touch  # noqa: E402

TRACKS, SPACE = jobs.load_tracks(), search.load_space()


class SumsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.txt").write_text("x")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "b.bin").write_bytes(b"y")
        session.write_sums(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_an_untouched_session_passes(self) -> None:
        self.assertEqual(verify.check_sums(self.root), [])

    def test_changed_missing_and_unlisted_files_are_named(self) -> None:
        (self.root / "a.txt").write_text("changed")
        (self.root / "sub" / "b.bin").unlink()
        (self.root / "c.txt").write_text("new")
        self.assertEqual(verify.check_sums(self.root),
                         ["a.txt: changed", "sub/b.bin: missing", "c.txt: not in SHA256SUMS"])

    def test_a_session_without_sums_fails(self) -> None:
        (self.root / "SHA256SUMS").unlink()
        self.assertEqual(verify.check_sums(self.root), ["SHA256SUMS: missing (the archive stage writes it)"])


def write_group(group: Path, planned: list[jobs.Job], binary: str) -> None:
    for i, job in enumerate(planned):
        run_dir = group / job.job_id
        run_dir.mkdir(parents=True)
        cmd = jobs.command(TRACKS, job, binary, Path("some/where/S") / job.job_id)
        (run_dir / "job.json").write_text(json.dumps({"job": asdict(job), "command": cmd,
                                                      "record": {"launch_wall": 1000.0 + i}}))


class PlanTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.group = Path(self.tmp.name)
        self.planned = jobs.tuning_jobs(TRACKS, SPACE, "metalpuffer")
        write_group(self.group, self.planned, "./metalpuffer")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def check(self) -> dict:
        return verify.check_runs(self.group, self.planned, TRACKS, "./metalpuffer")

    def edit(self, job_id: str, change) -> None:
        path = self.group / job_id / "job.json"
        path.write_text(json.dumps(change(json.loads(path.read_text()))))

    def test_the_planned_jobs_with_their_commands_pass(self) -> None:
        self.assertEqual(self.check(), {"problems": [], "notes": []})

    def test_a_job_that_differs_from_the_plan_is_named(self) -> None:
        self.edit("trial-05", lambda d: {**d, "job": {**d["job"], "config_args": ["--lr", "1"]}})
        self.assertEqual(self.check()["problems"], ["trial-05: the recorded job differs from the plan in config_args"])

    def test_a_command_the_plan_would_not_produce_is_named(self) -> None:
        self.edit("trial-07", lambda d: {**d, "command": [*d["command"], "--extra"]})
        problems = self.check()["problems"]
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("trial-07: the command differs from the plan's"))

    def test_missing_and_unplanned_runs_are_named(self) -> None:
        for path in (self.group / "trial-24").iterdir():
            path.unlink()
        (self.group / "trial-24").rmdir()
        extra = replace(self.planned[0], job_id="trial-99")
        write_group(self.group / "x", [extra], "./metalpuffer")
        (self.group / "x" / "trial-99").rename(self.group / "trial-99")
        (self.group / "x").rmdir()
        self.assertEqual(self.check()["problems"], ["trial-24: planned but not run", "trial-99: not in the plan"])

    def test_runs_launched_out_of_order_are_noted_not_failed(self) -> None:
        first, second = self.planned[0].job_id, self.planned[1].job_id
        self.edit(first, lambda d: {**d, "record": {"launch_wall": 2000.0}})
        got = self.check()
        self.assertEqual(got["problems"], [])
        self.assertEqual(got["notes"], [f"launch order differs from the plan from {second} on"])

    def test_interrupted_attempts_are_noted(self) -> None:
        (self.group / "trial-03.interrupted-1").mkdir()
        self.assertEqual(self.check()["notes"], ["trial-03.interrupted-1: an interrupted attempt, set aside"])


class SizesPlanTest(unittest.TestCase):
    """Amendment 4's size sweep is checked against its own plan, on both platforms."""

    def test_a_sizes_session_passes_against_the_size_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            group = Path(tmp)
            write_group(group, jobs.sizes_jobs(TRACKS, "metalpuffer"), "./metalpuffer")
            planned = verify._planned(group, "metalpuffer", "sizes", TRACKS)
            self.assertEqual(verify.check_runs(group, planned, TRACKS, "./metalpuffer"),
                             {"problems": [], "notes": []})

    def test_a_cuda_session_checks_its_sizes_directory_too(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part in ("tuning", "confirmatory", "sizes"):
                (root / part).mkdir()
            groups = verify.session_groups(root, "pufferlib", {})
        self.assertEqual({name: phase for name, (_, phase) in groups.items()},
                         {"tuning": "tuning", "confirmatory": "confirmatory", "sizes": "sizes"})


class CudaProvenanceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        pin = upstream.pin()
        self.state = {"pin": pin, "stages": {
            "fetch": {**pin, "head": pin["commit"], "files_verified": len(upstream.read_manifest(upstream.MANIFEST)[1])},
            "parity": {"passed": True, "summary": {"matched_all_exact": True}},
            "confirmatory": {"order": ["defaults-s101"]}}}
        run_dir = self.dir / "confirmatory" / "defaults-s101"
        run_dir.mkdir(parents=True)
        (run_dir / "job.json").write_text(json.dumps({"resolved_config": {"log": "logs/x.ini", "mismatches": []}}))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def check(self) -> list[str]:
        (self.dir / "session.json").write_text(json.dumps(self.state))
        return verify.check_cuda_provenance(self.dir)

    def test_a_pinned_verified_and_gated_session_passes(self) -> None:
        self.assertEqual(self.check(), [])

    def test_another_commit_fails(self) -> None:
        self.state["stages"]["fetch"]["head"] = "0" * 40
        self.assertEqual(self.check(), [f"fetch: PufferLib ran at {'0' * 40}, not the pinned "
                                        f"{upstream.pin()['commit']}"])

    def test_a_failed_or_skipped_parity_gate_fails(self) -> None:
        self.state["stages"]["parity"] = {"passed": False, "summary": {"matched_all_exact": False}}
        self.assertEqual(self.check(), ["parity: the gate did not pass, so no CUDA result is comparable"])
        del self.state["stages"]["parity"]
        self.assertEqual(self.check(), ["parity: never ran, so no CUDA result is comparable"])

    def test_a_run_without_a_resolved_configuration_fails(self) -> None:
        job = self.dir / "confirmatory" / "defaults-s101" / "job.json"
        job.write_text(json.dumps({"resolved_config": {"log": None, "mismatches": None}}))
        self.assertEqual(self.check(), ["defaults-s101: no PufferLib run log, so its configuration is unconfirmed"])


class ReevaluateTest(unittest.TestCase):
    """The stand-in scores a checkpoint at its steps in millions, so a recorded score can be checked."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.group = Path(self.tmp.name) / "confirmatory"
        self.evaluator = executable(Path(self.tmp.name) / "eval", STAND_IN)
        run_dir = self.group / "defaults-s101"
        protocol = TRACKS["eval"]
        records = []
        for k in (1, 2, 3):
            steps = k * 1_000_000
            name = f"checkpoints/breakout/defaults-s101/{steps:016d}.bin"
            touch(run_dir / name, 1000.0 + k)
            records.append({"file": name, "steps": steps, "mtime": 1000.0 + k, "final": k == 3,
                            "curve": {"score_mean": steps / 1e6, "envs": protocol["curve"]["envs"], "wall_s": 9.9}})
        (run_dir / "job.json").write_text(json.dumps({"job": {"job_id": "defaults-s101", "engine": "pufferlib",
                                                              "policy": {"hidden_size": 32, "num_layers": 4}}}))
        (run_dir / "evals.json").write_text(json.dumps({"protocol": protocol, "checkpoints": records}))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_recorded_results_are_reproduced_except_wall_time(self) -> None:
        got = verify.reevaluate(self.group, 2, seed=0, evaluator=self.evaluator)
        self.assertEqual(len(got), 2)
        self.assertTrue(all(r["same"] for r in got), got)

    def test_a_recorded_result_that_differs_is_reported(self) -> None:
        path = self.group / "defaults-s101" / "evals.json"
        evals = json.loads(path.read_text())
        for rec in evals["checkpoints"]:
            rec["curve"]["score_mean"] += 0.5
        path.write_text(json.dumps(evals))
        got = verify.reevaluate(self.group, 3, seed=0, evaluator=self.evaluator)
        self.assertEqual([r["differs"] for r in got], [["score_mean"]] * 3)


def tuning_trial(tuning: Path, trial: int, crossing_steps: int, crossing_time: float, final_steps: int) -> None:
    """A PufferLib trial copied back from the GPU machine, pruned to its crossing and final checkpoints."""
    run_dir = tuning / f"trial-{trial:02d}"
    threshold = TRACKS["thresholds"]["primary"][TRACKS["thresholds"]["tuning_objective"]]
    records = []
    for steps, final in ((crossing_steps, False), (final_steps, True)):
        name = f"checkpoints/breakout/trial-{trial:02d}/{steps:016d}.bin"
        touch(run_dir / name, 1000.0 + (crossing_time if not final else 99.0))
        records.append({"file": name, "steps": steps, "mtime": 1000.0 + (crossing_time if not final else 99.0),
                        "final": final, "curve": {"score_mean": threshold + 1.0 if not final else 60.0}})
    (run_dir / "job.json").write_text(json.dumps({
        "job": {"job_id": run_dir.name, "engine": "pufferlib", "seed": trial, "config_args": [], "batch": 1,
                "policy": {"hidden_size": 32, "num_layers": 4}},
        "record": {"launch_wall": 1000.0, "returncode": 0, "killed_reason": None, "wall_s": 100.0}}))
    (run_dir / "evals.json").write_text(json.dumps({"protocol": TRACKS["eval"], "tuning_threshold": threshold,
                                                    "checkpoints": records}))


class SelectionTest(unittest.TestCase):
    """Amendment 2: the kept checkpoints of PufferLib's trials are evaluated again on the Mac. The stand-in scores a
    checkpoint at its steps in millions, so a crossing recorded at fewer million steps than the threshold does not
    hold here."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.session = Path(self.tmp.name)
        self.evaluator = executable(self.session / "eval", STAND_IN)
        self.threshold = TRACKS["thresholds"]["primary"][TRACKS["thresholds"]["tuning_objective"]]
        (self.session / "tuned_pufferlib.json").write_text(json.dumps({"trial": 1}))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_a_selection_that_holds_on_the_mac_is_confirmed(self) -> None:
        over = int((self.threshold + 5) * 1e6)
        tuning_trial(self.session / "tuning", 1, over, 10.0, over + 1_000_000)
        tuning_trial(self.session / "tuning", 2, over, 20.0, over + 1_000_000)
        got = verify.check_selection(self.session, self.evaluator)
        self.assertEqual((got["chosen_here"], got["chosen_there"], got["changed"]), (1, 1, False))

    def test_a_crossing_that_does_not_hold_on_the_mac_changes_the_selection(self) -> None:
        under, over = int((self.threshold - 5) * 1e6), int((self.threshold + 5) * 1e6)
        tuning_trial(self.session / "tuning", 1, under, 10.0, over + 1_000_000)
        tuning_trial(self.session / "tuning", 2, over, 20.0, over + 1_000_000)
        got = verify.check_selection(self.session, self.evaluator)
        self.assertEqual((got["chosen_here"], got["chosen_there"], got["changed"]), (2, 1, True))
        self.assertEqual(got["trials"][0]["crossing_holds_here"], False)


if __name__ == "__main__":
    unittest.main()
