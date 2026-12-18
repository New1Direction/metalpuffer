"""Tests for checkpoint discovery, evaluation order, pruning and Track B selection (runner/evaluate.py,
runner/select_tuned.py). A stand-in evaluator scores each PufferLib checkpoint by its step count, so the logic runs
without training anything.

Run from the repository root: python3 bench/cross-platform/tests/test_evaluate.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import evaluate, jobs, search, select_tuned, sums  # noqa: E402

TRACKS = jobs.load_tracks()
THRESHOLD = TRACKS["thresholds"]["primary"]["intermediate"]
STAND_IN = """#!/usr/bin/env python3
import json, re, sys
args = sys.argv[1:]
spec = args[args.index("--policy") + 1]
steps = int(re.search(r"(\\d{16})\\.bin", spec).group(1))
print(json.dumps({"score_mean": steps / 1e6, "envs": int(args[args.index("--envs") + 1]), "policy": spec}))
"""
# Like STAND_IN until 30M steps; from there the policy has diverged and the evaluator reports non-finite logits.
DIVERGING = STAND_IN.replace(
    "print(json.dumps(",
    'if steps >= 30_000_000:\n'
    '    print(json.dumps({"error": "nonfinite_logits", "env": 0, "env_step": 0, "policy": spec}))\n'
    '    sys.exit(3)\n'
    'print(json.dumps(')
BROKEN = "#!/usr/bin/env python3\nimport sys\nsys.stderr.write('cannot open policy')\nsys.exit(1)\n"
# Stands in for `metalpuffer --convert SRC OUT`: OUT is written.
FAKE_CONVERTER = """#!/usr/bin/env python3
import sys
args = sys.argv[1:]
i = args.index("--convert")
open(args[i + 2], "w").write(args[i + 1])
"""
# Scores a converted MetalPuffer checkpoint, ck.<12 digits>.mpw, at its steps in millions.
MPW_STAND_IN = """#!/usr/bin/env python3
import json, re, sys
args = sys.argv[1:]
spec = args[args.index("--policy") + 1]
found = re.search(r"ck\\.(\\d{12})\\.mpw$", spec)
print(json.dumps({"score_mean": int(found.group(1)) / 1e6 if found else 0.0, "policy": spec}))
"""


def executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def touch(path: Path, mtime: float, size: int = 16) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    os.utime(path, (mtime, mtime))


def write_job(run_dir: Path, engine: str, job_id: str, launch: float = 1000.0, seed: int = 1,
              returncode: int = 0, killed: str | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    job = {"job_id": job_id, "engine": engine, "seed": seed, "config_args": ["--x", "1"], "batch": 1,
           "policy": {"hidden_size": 32, "num_layers": 4}}
    record = {"launch_wall": launch, "returncode": returncode, "killed_reason": killed, "wall_s": 10.0}
    (run_dir / "job.json").write_text(json.dumps({"job": job, "record": record}))


class DiscoveryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_metalpuffer_periodic_and_final_checkpoints_are_found_in_step_order(self) -> None:
        touch(self.dir / "ck.000000131072", 1002.0)
        touch(self.dir / "ck.000000065536", 1001.0)
        touch(self.dir / "ck", 1003.0)
        (self.dir / "train.jsonl").write_text('{"steps": 65536}\n{"steps": 196608}\n')
        found = evaluate.metalpuffer_checkpoints(self.dir)
        self.assertEqual([c.steps for c in found], [65536, 131072, 196608])
        self.assertEqual([c.final for c in found], [False, False, True])
        self.assertAlmostEqual(found[0].mtime, 1001.0, places=3)

    def test_a_final_checkpoint_at_a_periodic_step_counts_once_with_the_earlier_time(self) -> None:
        touch(self.dir / "ck.000000131072", 1002.0)
        touch(self.dir / "ck", 1004.0)
        (self.dir / "train.jsonl").write_text('{"steps": 131072}\n')
        found = evaluate.metalpuffer_checkpoints(self.dir)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].final)
        self.assertAlmostEqual(found[0].mtime, 1002.0, places=3)

    def test_a_killed_run_has_its_last_periodic_checkpoint_as_final(self) -> None:
        touch(self.dir / "ck.000000065536", 1001.0)
        touch(self.dir / "ck.000000131072", 1002.0)
        found = evaluate.metalpuffer_checkpoints(self.dir)
        self.assertEqual([c.final for c in found], [False, True])

    def test_a_final_checkpoint_without_a_log_is_an_error(self) -> None:
        touch(self.dir / "ck", 1003.0)
        with self.assertRaises(ValueError):
            evaluate.metalpuffer_checkpoints(self.dir)

    def test_a_diverged_run_logging_nan_still_gives_its_final_checkpoint_steps(self) -> None:
        write_job(self.dir, "metalpuffer", "trial-12")
        touch(self.dir / "ck", 1030.0)
        (self.dir / "train.jsonl").write_text('{"iter":1,"steps":262144,"vf_loss":1.56}\n'
                                              '{"iter":2,"steps":524288,"vf_loss":nan,"kl":-nan}\n'
                                              '{"iter":3,"steps":786432,"pg_loss":nan,"grad_norm":inf}\n')
        cks = evaluate.metalpuffer_checkpoints(self.dir)
        self.assertEqual([(c.steps, c.final) for c in cks], [(786432, True)])

    def test_pufferlib_checkpoints_are_read_from_its_own_layout(self) -> None:
        base = self.dir / "checkpoints" / "breakout" / "trial-01"
        touch(base / "0000000001048576.bin", 1001.0)
        touch(base / "0000000000524288.bin", 1000.5)
        touch(base / "notes.txt", 1000.0)
        found = evaluate.pufferlib_checkpoints(self.dir, "trial-01")
        self.assertEqual([c.steps for c in found], [524288, 1048576])
        self.assertTrue(found[-1].final)
        self.assertEqual(evaluate.pufferlib_checkpoints(self.dir, "trial-02"), [])


def set_time_ns(path: Path, mtime_ns: int) -> None:
    os.utime(path, ns=(mtime_ns, mtime_ns))


class RecordedTimesTest(unittest.TestCase):
    """Plan amendment 11: the runner records each checkpoint's file time when the run ends, and the finders use the
    recorded times, whatever a copy has since done to the files' own."""

    WRITTEN_NS = 1_766_012_345_678_901_234  # a time with a sub-second part, as the machine that ran the run saw it

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def metal_run(self) -> dict[str, int]:
        """Two periodic checkpoints and the final one, 1 s apart, with a conversion beside one; no train.jsonl."""
        names = ("ck.000000065536", "ck.000000131072", "ck")
        for k, name in enumerate(names):
            touch(self.dir / name, 0.0)
            set_time_ns(self.dir / name, self.WRITTEN_NS + k * 1_000_000_000)
        touch(self.dir / "ck.000000065536.mpw", 1000.0)
        return {name: self.WRITTEN_NS + k * 1_000_000_000 for k, name in enumerate(names)}

    def puffer_run(self) -> dict[str, int]:
        base = self.dir / "checkpoints" / "breakout" / "trial-01"
        want = {}
        for k in (1, 2):
            path = base / f"{k * 524_288:016d}.bin"
            touch(path, 0.0)
            set_time_ns(path, self.WRITTEN_NS + k)
            want[f"checkpoints/breakout/trial-01/{path.name}"] = self.WRITTEN_NS + k
        touch(base / "notes.txt", 1000.0)
        return want

    def truncate(self, names: dict[str, int]) -> None:
        """What the Mac's rsync did to a copied session: every file time loses its sub-second part."""
        for name, ns in names.items():
            set_time_ns(self.dir / name, ns - ns % 1_000_000_000)

    def test_every_metalpuffer_checkpoint_file_is_listed_with_its_time_in_nanoseconds(self) -> None:
        want = self.metal_run()

        self.assertEqual(evaluate.checkpoint_times(self.dir, "metalpuffer", "defaults-s101"), want)

    def test_every_pufferlib_checkpoint_file_is_listed_by_its_path_in_the_run(self) -> None:
        want = self.puffer_run()

        self.assertEqual(evaluate.checkpoint_times(self.dir, "pufferlib", "trial-01"), want)

    def test_a_run_that_kept_no_checkpoints_has_no_times(self) -> None:
        self.assertEqual(evaluate.checkpoint_times(self.dir, "metalpuffer", "track_a-s101"), {})
        self.assertEqual(evaluate.checkpoint_times(self.dir, "pufferlib", "track_a-s101"), {})

    def test_an_engine_whose_checkpoints_are_unknown_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "admiral"):
            evaluate.checkpoint_times(self.dir, "admiral", "x")

    def test_recorded_times_replace_the_files_own_for_metalpuffer(self) -> None:
        times = self.metal_run()
        (self.dir / "train.jsonl").write_text('{"steps": 65536}\n{"steps": 131072}\n{"steps": 196608}\n')
        self.truncate(times)

        found = evaluate.metalpuffer_checkpoints(self.dir, times)

        self.assertEqual([c.mtime for c in found], [ns / 1e9 for ns in times.values()])
        self.assertEqual([c.mtime for c in evaluate.metalpuffer_checkpoints(self.dir)],
                         [(ns - ns % 1_000_000_000) / 1e9 for ns in times.values()])  # the default: the files' own

    def test_recorded_times_replace_the_files_own_for_pufferlib(self) -> None:
        times = self.puffer_run()
        self.truncate(times)

        found = evaluate.pufferlib_checkpoints(self.dir, "trial-01", times=times)

        self.assertEqual([c.mtime for c in found], [ns / 1e9 for ns in times.values()])
        self.assertEqual([c.mtime for c in evaluate.pufferlib_checkpoints(self.dir, "trial-01")],
                         [float(self.WRITTEN_NS // 1_000_000_000)] * 2)

    def test_a_checkpoint_without_a_recorded_time_is_an_error_that_names_it(self) -> None:
        times = self.puffer_run()
        missing = "checkpoints/breakout/trial-01/0000000001048576.bin"
        with self.assertRaisesRegex(ValueError, missing):
            evaluate.pufferlib_checkpoints(self.dir, "trial-01", times={k: v for k, v in times.items() if k != missing})
        self.metal_run()
        with self.assertRaisesRegex(ValueError, r"ck\.000000065536"):
            evaluate.metalpuffer_checkpoints(self.dir, {})


class EvaluateRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "trial-01"
        self.stand_in = Path(self.tmp.name) / "stand_in.py"
        self.stand_in.write_text(STAND_IN)
        self.stand_in.chmod(self.stand_in.stat().st_mode | stat.S_IEXEC)
        write_job(self.dir, "pufferlib", "trial-01")
        base = self.dir / "checkpoints" / "breakout" / "trial-01"
        for k in range(1, 11):  # scores 10, 20, ..., 100 by the stand-in's rule
            touch(base / f"{k * 10_000_000:016d}.bin", 1000.0 + k)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_eval(self, until_crossing: bool, workers: int) -> dict:
        return evaluate.evaluate_run(self.dir, TRACKS, until_crossing=until_crossing, workers=workers,
                                     evaluator=self.stand_in)

    def test_all_mode_scores_every_checkpoint_and_the_final_one_again_with_the_final_protocol(self) -> None:
        evals = self.run_eval(until_crossing=False, workers=3)
        self.assertTrue(all("curve" in c for c in evals["checkpoints"]))
        self.assertEqual(evals["final_eval"]["steps"], 100_000_000)
        self.assertEqual(evals["final_eval"]["result"]["envs"], TRACKS["eval"]["final"]["envs"])
        self.assertEqual(evals["checkpoints"][0]["curve"]["envs"], TRACKS["eval"]["curve"]["envs"])
        self.assertNotIn("policy", evals["checkpoints"][0]["curve"])
        self.assertTrue((self.dir / "evals.json").exists())

    def test_until_crossing_stops_after_the_batch_that_first_reaches_the_threshold(self) -> None:
        evals = self.run_eval(until_crossing=True, workers=2)
        scored = [c["steps"] for c in evals["checkpoints"] if "curve" in c]
        self.assertEqual(scored, [k * 10_000_000 for k in range(1, 7)])  # 50 is reached in the third batch of 2
        self.assertIsNone(evals["final_eval"])
        crossing = evaluate.first_crossing(evals, THRESHOLD)
        self.assertEqual(crossing["steps"], 50_000_000)

    def test_every_checkpoint_is_hashed_whether_or_not_it_was_scored(self) -> None:
        evals = self.run_eval(until_crossing=True, workers=1)
        self.assertEqual(len(evals["checkpoints"]), 10)
        self.assertTrue(all(len(c["sha256"]) == 64 for c in evals["checkpoints"]))

    def test_a_diverged_checkpoint_is_recorded_without_a_score_and_never_crosses(self) -> None:
        evals = evaluate.evaluate_run(self.dir, TRACKS, until_crossing=True, workers=2,
                                      evaluator=executable(Path(self.tmp.name) / "diverging.py", DIVERGING))
        curves = [c["curve"] for c in evals["checkpoints"]]
        self.assertEqual(len(curves), 10)  # no checkpoint reached the threshold, so every one was evaluated
        self.assertEqual([evaluate.score(c) for c in curves[:3]], [10.0, 20.0, None])
        self.assertTrue(all(c["error"] == "nonfinite_logits" and "score_mean" not in c for c in curves[2:]))
        self.assertIsNone(evaluate.first_crossing(evals, THRESHOLD))
        evaluate.prune(self.dir, evals)
        left = sorted(p.name for p in (self.dir / "checkpoints" / "breakout" / "trial-01").iterdir())
        self.assertEqual(left, [f"{100_000_000:016d}.bin"])

    def test_any_other_evaluator_failure_stops_the_evaluation(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "cannot open policy"):
            evaluate.evaluate_run(self.dir, TRACKS, until_crossing=True, workers=2,
                                  evaluator=executable(Path(self.tmp.name) / "broken.py", BROKEN))
        self.assertFalse((self.dir / "evals.json").exists())

    def test_pruning_keeps_only_the_final_and_the_first_crossing_checkpoints(self) -> None:
        evals = self.run_eval(until_crossing=True, workers=2)
        removed = evaluate.prune(self.dir, evals)
        left = sorted(p.name for p in (self.dir / "checkpoints" / "breakout" / "trial-01").iterdir())
        self.assertEqual(left, [f"{50_000_000:016d}.bin", f"{100_000_000:016d}.bin"])
        self.assertEqual(len(removed), 8)

    def test_a_run_recorded_before_amendment_11_is_timed_by_its_files_and_says_so(self) -> None:
        evals = self.run_eval(until_crossing=False, workers=3)
        self.assertEqual(evals["time_source"], "file")
        self.assertEqual([c["mtime"] for c in evals["checkpoints"]], [1000.0 + k for k in range(1, 11)])
        self.assertEqual(json.loads((self.dir / "evals.json").read_text())["time_source"], "file")

    def test_the_times_the_runner_recorded_are_used_whatever_the_files_say_now(self) -> None:
        recorded = evaluate.checkpoint_times(self.dir, "pufferlib", "trial-01")
        times = {name: ns + 250_000_000 for name, ns in recorded.items()}  # written a quarter second past each second
        info = json.loads((self.dir / "job.json").read_text())
        (self.dir / "job.json").write_text(json.dumps({**info, evaluate.TIMES_KEY: times}))

        evals = self.run_eval(until_crossing=False, workers=3)

        self.assertEqual(evals["time_source"], "recorded")
        self.assertEqual([c["mtime"] for c in evals["checkpoints"]], [1000.25 + k for k in range(1, 11)])
        self.assertEqual(json.loads((self.dir / "evals.json").read_text())["time_source"], "recorded")

    def test_a_checkpoint_the_runner_did_not_time_stops_the_evaluation(self) -> None:
        info = json.loads((self.dir / "job.json").read_text())
        (self.dir / "job.json").write_text(json.dumps({**info, evaluate.TIMES_KEY: {}}))
        with self.assertRaisesRegex(ValueError, r"\d{16}\.bin"):
            self.run_eval(until_crossing=False, workers=3)
        self.assertFalse((self.dir / "evals.json").exists())


class MetalPufferConversionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.session = root / "session"
        self.dir = self.session / "defaults-s101"
        write_job(self.dir, "metalpuffer", "defaults-s101")
        touch(self.dir / "ck.000000065536", 1001.0)
        touch(self.dir / "ck.000000131072", 1002.0)
        (self.dir / "train.jsonl").write_text('{"steps": 65536}\n{"steps": 131072}\n')
        self.converter = executable(root / "metalpuffer", FAKE_CONVERTER)
        self.evaluator = executable(root / "eval", MPW_STAND_IN)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_conversions_are_removed_once_the_run_is_evaluated(self) -> None:
        evals = evaluate.evaluate_run(self.dir, TRACKS, workers=2, evaluator=self.evaluator,
                                      metalpuffer=self.converter)
        self.assertEqual([c["curve"]["score_mean"] for c in evals["checkpoints"]], [0.065536, 0.131072])
        self.assertEqual(sorted(self.dir.glob("*.mpw")), [])

    def test_evaluating_a_sealed_session_extends_its_seal(self) -> None:
        sums.write_sums(self.session)
        argv = ["evaluate", str(self.dir), "--evaluator", str(self.evaluator), "--metalpuffer", str(self.converter)]
        printed = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(printed):
            evaluate.main()
        self.assertIn("seal extended to the evaluations", printed.getvalue())
        self.assertEqual(sums.check_sums(self.session), [])
        self.assertIn("defaults-s101/evals.json", sums.read_sums(self.session))


class SelectionTest(unittest.TestCase):
    def result(self, trial: int, time_s: float | None, final: float | None) -> dict:
        return {"trial": trial, "time_to_threshold_s": time_s, "final_score": final}

    def test_trials_reaching_the_threshold_rank_first_fastest_first(self) -> None:
        ranked = select_tuned.rank([self.result(1, 30.0, 60), self.result(2, None, 99), self.result(3, 12.0, 51)])
        self.assertEqual([r["trial"] for r in ranked], [3, 1, 2])

    def test_the_rest_rank_by_final_score_and_a_trial_without_one_ranks_last(self) -> None:
        ranked = select_tuned.rank([self.result(1, None, None), self.result(2, None, 7.5), self.result(3, None, 9.0)])
        self.assertEqual([r["trial"] for r in ranked], [3, 2, 1])

    def test_ties_go_to_the_lower_trial_number(self) -> None:
        ranked = select_tuned.rank([self.result(5, 10.0, 1), self.result(4, 10.0, 1)])
        self.assertEqual([r["trial"] for r in ranked], [4, 5])
        ranked = select_tuned.rank([self.result(9, None, 3.0), self.result(8, None, 3.0)])
        self.assertEqual([r["trial"] for r in ranked], [8, 9])

    def test_a_trial_that_diverged_after_crossing_keeps_its_time_and_has_no_final_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "trial-03"
            write_job(run_dir, "metalpuffer", "trial-03", launch=1000.0, seed=3, returncode=1)
            nonfinite = {"error": "nonfinite_logits", "env": 0, "env_step": 0}
            evals = {"checkpoints": [
                {"file": "a", "steps": 1, "mtime": 1020.0, "final": False, "curve": {"score_mean": THRESHOLD + 1}},
                {"file": "b", "steps": 2, "mtime": 1030.0, "final": True, "curve": nonfinite}]}
            (run_dir / "evals.json").write_text(json.dumps(evals))
            result = select_tuned.trial_result(run_dir, THRESHOLD)
        self.assertAlmostEqual(result["time_to_threshold_s"], 20.0)
        self.assertIsNone(result["final_score"])

    def test_amendment_10s_limit_admits_networks_up_to_hidden_128_by_8_layers(self) -> None:
        self.assertTrue(select_tuned.within_limits({"hidden_size": 128, "num_layers": 8}))
        self.assertTrue(select_tuned.within_limits({"hidden_size": 256, "num_layers": 2}))
        self.assertFalse(select_tuned.within_limits({"hidden_size": 512, "num_layers": 1}))
        self.assertFalse(select_tuned.within_limits({"hidden_size": 256, "num_layers": 3}))

    def tuning_session(self, tmp: str, engine: str, fastest: int, second: int) -> Path:
        """Every planned trial, finished; `fastest` reaches the threshold first, `second` next, the rest never."""
        session = Path(tmp) / "tuning"
        for job in jobs.tuning_jobs(TRACKS, search.load_space(), "pufferlib"):
            run_dir = session / job.job_id
            write_job(run_dir, engine, job.job_id, launch=1000.0, seed=job.seed)
            info = json.loads((run_dir / "job.json").read_text())
            info["job"]["policy"] = dict(job.policy)
            (run_dir / "job.json").write_text(json.dumps(info))
            reached = {fastest: 1005.0, second: 1030.0}.get(job.seed)
            score = THRESHOLD if reached else 1.0
            evals = {"tuning_threshold": THRESHOLD, "checkpoints": [
                {"file": "a", "steps": 1, "mtime": reached or 1040.0, "final": True, "curve": {"score_mean": score}}]}
            (run_dir / "evals.json").write_text(json.dumps(evals))
        return session

    def test_a_cuda_trial_over_amendment_10s_limit_is_never_selected(self) -> None:
        over = sorted(j.seed for j in jobs.tuning_jobs(TRACKS, search.load_space(), "pufferlib")
                      if not select_tuned.within_limits(j.policy))
        with tempfile.TemporaryDirectory() as tmp:
            chosen = select_tuned.select(self.tuning_session(tmp, "pufferlib", 17, 2), "pufferlib", TRACKS,
                                         search.load_space())
        self.assertEqual(over, [5, 6, 7, 8, 12, 14, 17, 18, 21, 24])
        self.assertEqual(chosen["trial"], 2)
        self.assertEqual(chosen["excluded_over_limit"], over)
        self.assertNotIn(17, [r["trial"] for r in chosen["ranking"]])

    def test_metalpuffers_selection_is_left_as_it_was(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            chosen = select_tuned.select(self.tuning_session(tmp, "metalpuffer", 17, 2), "metalpuffer", TRACKS,
                                         search.load_space())
        self.assertEqual(chosen["trial"], 17)
        self.assertNotIn("excluded_over_limit", chosen)

    def test_the_time_to_threshold_counts_from_process_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "trial-07"
            write_job(run_dir, "pufferlib", "trial-07", launch=1000.0, seed=7)
            evals = {"checkpoints": [
                {"file": "a", "steps": 1, "mtime": 1010.0, "final": False, "curve": {"score_mean": 10.0}},
                {"file": "b", "steps": 2, "mtime": 1025.5, "final": False, "curve": {"score_mean": THRESHOLD}},
                {"file": "c", "steps": 3, "mtime": 1040.0, "final": True, "curve": {"score_mean": 40.0}}]}
            (run_dir / "evals.json").write_text(json.dumps(evals))
            result = select_tuned.trial_result(run_dir, THRESHOLD)
        self.assertAlmostEqual(result["time_to_threshold_s"], 25.5)
        self.assertEqual(result["steps_to_threshold"], 2)
        self.assertEqual(result["final_score"], 40.0)


if __name__ == "__main__":
    unittest.main()
