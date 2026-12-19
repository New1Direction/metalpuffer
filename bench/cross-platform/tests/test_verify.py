"""Tests for verify.py on synthetic sessions: checksums, file times, the planned jobs and their commands, launch
order, the CUDA session's provenance, and re-evaluation with a stand-in evaluator.

Run from the repository root: python3 bench/cross-platform/tests/test_verify.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify  # noqa: E402
from analysis import runs  # noqa: E402
from runner import jobs, search, session, upstream  # noqa: E402
from test_evaluate import STAND_IN, executable, touch  # noqa: E402
from test_runs import write_job as write_run_job  # noqa: E402
from test_runs import write_short_puffer_run  # noqa: E402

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

    def test_the_seals_notes_are_reported_before_the_groups_notes(self) -> None:
        result = {"sums_notes": ["session.json: differs from the seal only by the archive stage's record"],
                  "groups": {"confirmatory": {"notes": ["launch order differs from the plan from x on"]}}}

        self.assertEqual(verify.report_notes(result),
                         ["session.json: differs from the seal only by the archive stage's record",
                          "launch order differs from the plan from x on"])


class TimesTest(unittest.TestCase):
    """Plan amendment 11: a session's file times are checked against its seal's MTIMES, as its bytes are against
    SHA256SUMS."""

    WRITTEN_NS = 1_766_012_345_678_901_234

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = Path(self.tmp.name) / "confirmatory-x"
        self.run = self.session / "defaults-s101"
        self.run.mkdir(parents=True)
        (self.session / "session.json").write_text(json.dumps({"engine": "metalpuffer", "phase": "confirmatory"}))
        for k in (1, 2):
            path = self.run / f"ck.{k * 65_536:012d}"
            path.write_bytes(b"\0" * 16)
            os.utime(path, ns=(self.WRITTEN_NS + k, self.WRITTEN_NS + k))
        session.write_sums(self.session)

    def test_a_session_whose_file_times_match_its_seal_has_no_time_problem(self) -> None:
        report = verify.verify_session(self.session)
        self.assertEqual((report["sums"], report["times"], report["sums_notes"]), ([], [], []))

    def test_file_times_a_copy_truncated_fail_the_session(self) -> None:
        for path in self.run.iterdir():
            whole = path.stat().st_mtime_ns // 1_000_000_000 * 1_000_000_000
            os.utime(path, ns=(whole, whole))
        report = verify.verify_session(self.session)
        line = ("2 of 2 file times lost their sub-second part: a copy truncated them "
                "(first: defaults-s101/ck.000000065536, defaults-s101/ck.000000131072)")
        self.assertEqual((report["sums"], report["times"]), ([], [line]))
        self.assertIn(line, report["problems"])

    def test_a_seal_from_before_the_amendment_is_a_note_not_a_problem(self) -> None:
        (self.session / "MTIMES").unlink()
        listed = (self.session / "SHA256SUMS").read_text().splitlines()
        (self.session / "SHA256SUMS").write_text("\n".join(x for x in listed if not x.endswith("  MTIMES")) + "\n")
        report = verify.verify_session(self.session)
        self.assertEqual((report["sums"], report["times"]), ([], []))
        self.assertEqual(verify.report_notes(report)[0], "MTIMES: none, so file times cannot be checked (sealed before "
                                                         "BENCHMARK_PLAN.md amendment 11)")


class LostTimesTest(unittest.TestCase):
    """Plan amendment 11: where a group of runs says a copy truncated its checkpoint file times, the whole seconds that
    survived must fit each run's reconstruction. The runs are test_runs.py's short PufferLib run."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.session = Path(self.tmp.name) / "cuda-x"
        self.group = self.session / "confirmatory"
        self.group.mkdir(parents=True)
        (self.session / "session.json").write_text(json.dumps({"engine": "pufferlib", "stages": {}}))
        tuned = {"engine": "pufferlib", "args": [], "total_agents": 4096, "horizon": 32, "hidden_size": 32,
                 "num_layers": 4}
        (self.session / "tuned_pufferlib.json").write_text(json.dumps(tuned))

    def declare(self) -> None:
        (self.group / runs.TIMES_LOST_FILE).write_text(json.dumps({"amendment": 11, "reason": "copied by rsync"}))

    def test_whole_seconds_that_fit_every_run_s_reconstruction_pass(self) -> None:
        write_short_puffer_run(self.group / "defaults-s101")
        write_run_job(self.group / "track_a-s101", "pufferlib", "track_a", 101, footprint=None)  # keeps no checkpoints
        self.declare()
        report = verify.verify_session(self.session)
        self.assertEqual(report["lost_times"], {"confirmatory": {"runs": 1, "inconsistent": []}})
        self.assertEqual([p for p in report["problems"] if "amendment 11" in p], [])

    def test_whole_seconds_that_no_offset_fits_are_a_problem_that_names_the_run(self) -> None:
        write_short_puffer_run(self.group / "defaults-s101")
        write_short_puffer_run(self.group / "defaults-s102", seconds=[1001.0, 1000.0, 1001.0, 1001.0, 1001.0])
        self.declare()
        report = verify.verify_session(self.session)
        self.assertEqual(report["lost_times"], {"confirmatory": {"runs": 2, "inconsistent": ["defaults-s102"]}})
        self.assertIn("defaults-s102: no offset from launch to its engine clock fits the whole seconds of its "
                      "checkpoint file times (amendment 11)", report["problems"])
        self.assertFalse(any(p.startswith("defaults-s101: no offset") for p in report["problems"]))

    def test_a_group_that_declares_no_loss_is_not_checked(self) -> None:
        write_short_puffer_run(self.group / "defaults-s101", truncate=False)
        report = verify.verify_session(self.session)
        self.assertEqual(report["lost_times"], {})
        self.assertEqual(verify.lost_times_lines(report), [])

    def test_each_checked_group_is_one_line_of_the_printed_result(self) -> None:
        result = {"lost_times": {"confirmatory": {"runs": 60, "inconsistent": ["tuned-s104"]}}}
        self.assertEqual(verify.lost_times_lines(result),
                         ["lost times (confirmatory): the whole seconds of the checkpoint file times fit the "
                          "reconstruction in 59 of 60 runs (amendment 11)"])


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


FINAL_SHA = "a" * 64


def native_run(group: Path, kind: str, engine: str, *, reference: float = 10.0, evaluated: float = 10.0,
               played_sha: str = FINAL_SHA) -> Path:
    """A Track C run with its final evaluation and its native evaluation (amendment 5), as runner/evaluate.py and
    runner/native_eval.py write them, reduced to what verify reads. The two SDs differ on purpose: a sum of squares
    depends on the order the episodes are added in, so the SD is not compared."""
    run = group / f"{kind}-s101"
    run.mkdir(parents=True)
    (run / "job.json").write_text(json.dumps({"job": {"job_id": run.name, "kind": kind, "engine": engine},
                                              "record": {"launch_wall": 1000.0}}))
    summary = {"episodes": 1024, "truncated": 0, "steps_mean": 400.0}
    (run / "evals.json").write_text(json.dumps({
        "checkpoints": [{"file": "ck", "steps": 1, "final": True, "sha256": FINAL_SHA}],
        "final_eval": {"file": "ck", "result": {**summary, "score_mean": evaluated, "score_sd": 1.0}}}))
    (run / "native.json").write_text(json.dumps({
        "checkpoint": {"file": "ck", "steps": 1, "sha256": played_sha},
        "report": {"result": {"reference": {**summary, "score_mean": reference, "score_sd": 2.0},
                              "native": {**summary, "score_mean": reference + 1.0, "score_sd": 2.0}}}}))
    return run


class NativeTest(unittest.TestCase):
    """Amendment 5: a native evaluation played its run's final checkpoint, and on the Mac, where the run was evaluated,
    its reference side reproduces the final evaluation."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.group = Path(self.tmp.name) / "confirmatory"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_a_metal_reference_side_that_reproduces_the_final_evaluation_passes(self) -> None:
        native_run(self.group, "tuned", "metalpuffer")
        got = verify.check_native(self.group, "metalpuffer")
        self.assertEqual((got["played"], got["missing"], got["problems"]), (["tuned-s101"], [], []))

    def test_a_metal_reference_side_that_differs_from_the_final_evaluation_is_a_problem(self) -> None:
        native_run(self.group, "tuned", "metalpuffer", reference=10.5)
        problems = verify.check_native(self.group, "metalpuffer")["problems"]
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("tuned-s101: "), problems)

    def test_a_cuda_reference_side_that_differs_is_reported_not_failed(self) -> None:
        native_run(self.group, "tuned", "pufferlib", reference=10.5)  # it ran on the GPU machine's CPU
        got = verify.check_native(self.group, "pufferlib")
        self.assertEqual((got["reference_differs"], got["problems"]), (["tuned-s101"], []))

    def test_a_native_evaluation_of_another_checkpoint_is_a_problem_on_either_platform(self) -> None:
        for engine in ("metalpuffer", "pufferlib"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                group = Path(tmp)
                native_run(group, "defaults", engine, played_sha="b" * 64)
                problems = verify.check_native(group, engine)["problems"]
                self.assertEqual(len(problems), 1)
                self.assertIn("final checkpoint", problems[0])

    def test_a_track_c_run_without_a_native_evaluation_is_listed_and_track_a_is_left_out(self) -> None:
        run = native_run(self.group, "defaults", "metalpuffer")
        (run / "native.json").unlink()
        track_a = self.group / "track_a-s101"
        track_a.mkdir()
        (track_a / "job.json").write_text(json.dumps({"job": {"job_id": track_a.name, "kind": "track_a",
                                                              "engine": "metalpuffer"}}))
        got = verify.check_native(self.group, "metalpuffer")
        self.assertEqual((got["played"], got["missing"], got["problems"]), ([], ["defaults-s101"], []))

    def test_an_interrupted_attempt_set_aside_is_not_counted(self) -> None:
        native_run(self.group, "defaults", "metalpuffer")
        attempt = self.group / "defaults-s101.interrupted-1"
        attempt.mkdir()
        (attempt / "job.json").write_text(json.dumps({"job": {"job_id": "defaults-s101", "kind": "defaults",
                                                              "engine": "metalpuffer"}}))
        got = verify.check_native(self.group, "metalpuffer")
        self.assertEqual((got["played"], got["missing"]), (["defaults-s101"], []))

    def test_a_metal_session_counts_its_native_problems(self) -> None:
        session_dir = self.group
        native_run(session_dir, "tuned", "metalpuffer", reference=10.5)
        (session_dir / "session.json").write_text(json.dumps({"engine": "metalpuffer", "phase": "confirmatory"}))
        report = verify.verify_session(session_dir)
        self.assertIn("native", report["groups"][session_dir.name])
        self.assertTrue(any(p.startswith("tuned-s101: ") and "native" in p for p in report["problems"]),
                        report["problems"])


def tuning_trial(tuning: Path, trial: int, crossing_steps: int, crossing_time: float, final_steps: int,
                 policy: dict | None = None) -> None:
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
                "policy": policy or {"hidden_size": 32, "num_layers": 4}},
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

    def test_a_trial_over_amendment_10s_limit_is_left_out_of_the_check(self) -> None:
        over = int((self.threshold + 5) * 1e6)
        (self.session / "tuned_pufferlib.json").write_text(json.dumps({"trial": 2}))
        tuning_trial(self.session / "tuning", 1, over, 10.0, over + 1_000_000, {"hidden_size": 1024, "num_layers": 6})
        tuning_trial(self.session / "tuning", 2, over, 20.0, over + 1_000_000)
        got = verify.check_selection(self.session, self.evaluator)
        self.assertEqual((got["chosen_here"], got["chosen_there"], got["changed"]), (2, 2, False))
        self.assertEqual([t["trial"] for t in got["trials"]], [2])


if __name__ == "__main__":
    unittest.main()
