"""Tests for the learning-quality check's analysis (optimization/learning_compare.py).

Run from the repository root: python3 bench/cross-platform/tests/test_learning_compare.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import Checkpoint, Run  # noqa: E402
from optimization import learning_compare as lc  # noqa: E402
from runner import jobs  # noqa: E402

FINISHED = "[metalpuffer] Finished puffer_breakout (gpu-fp16): steps=100 | NaNs=NO | perf=0.1\n"


def run(seed: int, final: float | None, curve: list[float | None], kind: str = "tuned", returncode: int = 0) -> Run:
    cks = tuple(Checkpoint(steps=100 * (i + 1), mtime=1000.0 + 10 * (i + 1), final=i == len(curve) - 1, score=s)
                for i, s in enumerate(curve))
    n = len(curve)
    return Run(job_id=f"{kind}-s{seed}", engine="metalpuffer", kind=kind, seed=seed, batch=100, budget_steps=100 * n,
               launch_wall=1000.0, exit_wall=1000.0 + 10 * n + 1, wall_s=10.0 * n + 1, returncode=returncode,
               killed_reason=None, user_cpu_s=0.0, sys_cpu_s=0.0, max_rss_bytes=0, peak_footprint_bytes=None,
               log_points=((0, 0.0), (100 * n, 10.0 * n)), engine_metrics={}, checkpoints=cks, final_score=final)


def pairs_with(differences: list[float], option_curve: list[float | None] | None = None) -> list[tuple[Run, Run]]:
    out = []
    for i, d in enumerate(differences):
        base = 140.0 + 3 * i
        out.append((run(101 + i, base, [10.0, 60.0, base]),
                    run(101 + i, base + d, option_curve or [10.0, 60.0, base + d])))
    return out


def stdouts(pairs: list[tuple[Run, Run]], text: str = FINISHED) -> dict[int, str]:
    return {o.seed: text for _, o in pairs}


PROTOCOL = {"curve": {"envs": 256, "seed": 900001}, "final": {"envs": 1024, "seed": 900002}}


def evaluation(sha: str = lc.EVALUATOR_SHA256, protocol: dict | None = None, mode: str = "all") -> dict:
    return {"evaluator": {"file": "build/breakout_eval", "sha256": sha}, "protocol": protocol or PROTOCOL, "mode": mode}


def inputs(pairs: list[tuple[Run, Run]]) -> dict:
    """What input_problems reads about a learning check that ran as the plan says."""
    return {"pairs": pairs, "seeds": [o.seed for _, o in pairs], "protocol": PROTOCOL,
            "stdouts": stdouts(pairs, lc.ENGAGED + "\n" + FINISHED),
            "options": {o.seed: dict(lc.OPTION) for _, o in pairs},
            "evaluations": {f"{side}/{r.job_id}": evaluation() for b, o in pairs for side, r in (("baseline", b),
                                                                                                ("option", o))}}


class InputTest(unittest.TestCase):
    def test_the_runs_the_plan_describes_raise_no_problem(self):
        self.assertEqual(lc.input_problems(**inputs(pairs_with([1.0, 2.0, 3.0]))), [])

    def test_a_planned_seed_missing_from_the_option_session_is_refused(self):
        given = inputs(pairs_with([1.0, 2.0, 3.0]))
        given["pairs"] = [p for p in given["pairs"] if p[1].seed != 102]
        problems = lc.input_problems(**given)
        self.assertTrue(any("102" in p for p in problems), problems)

    def test_a_run_launched_without_the_option_is_refused(self):
        given = inputs(pairs_with([1.0, 2.0, 3.0]))
        given["options"][103] = {}
        self.assertTrue(any("103" in p for p in lc.input_problems(**given)))

    def test_a_run_whose_engine_never_took_the_option_path_is_refused(self):
        given = inputs(pairs_with([1.0, 2.0, 3.0]))
        given["stdouts"][101] = FINISHED
        self.assertTrue(any("101" in p for p in lc.input_problems(**given)))

    def test_an_evaluation_missing_or_not_as_the_plan_says_is_refused(self):
        for bad in (None, evaluation(sha="0" * 64), evaluation(protocol={"curve": {"envs": 8}}),
                    evaluation(mode="until_crossing")):
            given = inputs(pairs_with([1.0, 2.0, 3.0]))
            given["evaluations"]["baseline/tuned-s102"] = bad
            self.assertTrue(any("baseline/tuned-s102" in p for p in lc.input_problems(**given)), bad)


class PairTest(unittest.TestCase):
    def test_runs_pair_by_seed_and_other_arms_are_left_out(self):
        base = [run(102, 1.0, [1.0]), run(101, 2.0, [2.0]), run(101, 9.0, [9.0], kind="defaults")]
        option = [run(101, 3.0, [3.0]), run(102, 4.0, [4.0])]
        self.assertEqual([(b.final_score, o.final_score) for b, o in lc.pair_runs(base, option)], [(2.0, 3.0), (1.0, 4.0)])

    def test_an_option_seed_without_a_baseline_run_is_refused(self):
        with self.assertRaisesRegex(ValueError, "103"):
            lc.pair_runs([run(101, 1.0, [1.0])], [run(101, 1.0, [1.0]), run(103, 1.0, [1.0])])


class VerdictTest(unittest.TestCase):
    def test_a_small_mean_difference_with_every_run_reaching_50_is_kept(self):
        pairs = pairs_with([-5.0, 3.0, -2.0, 4.0, -1.0, 2.0])
        v = lc.verdict(pairs, stdouts(pairs))
        self.assertTrue(v["keep"])
        self.assertAlmostEqual(v["mean_difference"], 1.0 / 6.0)
        self.assertLess(v["bca_ci95"][0], v["mean_difference"])
        self.assertGreater(v["signflip_p"], 0.5)

    def test_an_interval_reaching_below_the_margin_is_not_kept(self):
        pairs = pairs_with([-60.0, 20.0, -50.0, 10.0, -40.0, 0.0])
        v = lc.verdict(pairs, stdouts(pairs))
        self.assertFalse(v["keep"])
        self.assertLess(v["t"]["ci"][0], lc.MARGIN)
        self.assertGreater(v["t"]["ci"][1], lc.MARGIN)

    def test_a_run_that_never_reaches_50_is_not_kept(self):
        pairs = pairs_with([0.0, 0.0, 0.0])
        pairs = [(b, run(o.seed, b.final_score, [10.0, 40.0, b.final_score if o.seed != 102 else 45.0]))
                 for b, o in pairs]
        v = lc.verdict(pairs, stdouts(pairs))
        self.assertFalse(v["keep"])
        self.assertEqual(v["missed_50"], [102])

    def test_a_run_with_a_non_finite_value_or_an_unscored_checkpoint_is_not_kept(self):
        pairs = pairs_with([0.0, 1.0, -1.0])
        flagged = {**stdouts(pairs), 102: FINISHED.replace("NaNs=NO", "NaNs=YES")}
        self.assertEqual(lc.verdict(pairs, flagged)["unstable_seeds"], [102])
        unscored = [(b, run(o.seed, o.final_score, [10.0, None, o.final_score] if o.seed == 103 else
                            [10.0, 60.0, o.final_score])) for b, o in pairs]
        v = lc.verdict(unscored, stdouts(unscored))
        self.assertEqual((v["keep"], v["unstable_seeds"]), (False, [103]))


SCRIPT = Path(__file__).resolve().parents[1] / "optimization" / "learning_compare.py"
BATCH = 4_194_304  # the tuned arm's samples per iteration


def write_run(session: Path, seed: int, final: float, option: bool, with_job: bool = True) -> None:
    """A finished, evaluated tuned run in the layout the runners and runner/evaluate.py write."""
    d = session / f"tuned-s{seed}"
    d.mkdir(parents=True)
    (d / "stdout.log").write_text((lc.ENGAGED + "\n" if option else "") + FINISHED)
    (d / "train.jsonl").write_text("".join(json.dumps({"steps": BATCH * k, "elapsed_s": 10.0 * k}) + "\n"
                                           for k in range(1, 14)))
    cks = [{"steps": BATCH * (i + 1), "mtime": 1000.0 + i, "final": i == 12,
            "curve": {"score_mean": 60.0 if i > 2 else 10.0}} for i in range(13)]
    (d / "evals.json").write_text(json.dumps({
        "checkpoints": cks, "final_eval": {"result": {"score_mean": final}}, "mode": lc.EVAL_MODE,
        "evaluator": {"file": "build/breakout_eval", "sha256": lc.EVALUATOR_SHA256},
        "protocol": jobs.load_tracks()["eval"]}))
    if with_job:
        job = {"job_id": f"tuned-s{seed}", "engine": "metalpuffer", "kind": "tuned", "seed": seed, "batch": BATCH}
        rec = {"launch_wall": 990.0, "exit_wall": 1200.0, "wall_s": 210.0, "returncode": 0, "killed_reason": None,
               "user_cpu_s": 1.0, "sys_cpu_s": 1.0, "max_rss_bytes": 1, "peak_footprint_bytes": None}
        (d / "job.json").write_text(json.dumps({"job": job, "record": rec,
                                                **({"engine_options": dict(lc.OPTION)} if option else {})}))


class MainTest(unittest.TestCase):
    """The command itself, on sessions written to disk."""

    def sessions(self, tmp: Path, skip_job: int | None = None) -> tuple[Path, Path]:
        base, opt = tmp / "base", tmp / "opt"
        for i, seed in enumerate(range(101, 131)):
            write_run(base, seed, 140.0 + i, option=False)
            write_run(opt, seed, 141.0 + i - 2 * (i % 2), option=True, with_job=seed != skip_job)
        return base, opt

    def run_main(self, base: Path, opt: Path, out: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(SCRIPT), "--baseline", str(base), "--option", str(opt),
                               "--out", str(out)], capture_output=True, text=True)

    def test_complete_sessions_get_a_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, opt = self.sessions(Path(tmp))
            done = self.run_main(base, opt, Path(tmp) / "out")
            self.assertEqual(done.returncode, 0, done.stderr)
            result = json.loads((Path(tmp) / "out" / "learning_check.json").read_text())
            self.assertEqual((result["seeds"], result["verdict"]["keep"]), (list(range(101, 131)), True))

    def test_a_run_missing_from_the_option_session_gets_no_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, opt = self.sessions(Path(tmp), skip_job=117)
            done = self.run_main(base, opt, Path(tmp) / "out")
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("117", done.stderr)
            self.assertFalse((Path(tmp) / "out").exists())


if __name__ == "__main__":
    unittest.main()
