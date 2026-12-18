"""Tests for runner/native_eval.py, which plays each run's final checkpoint in its own engine's env through the parity
harness's --mode native (BENCHMARK_PLAN.md, amendment 5). A stand-in harness records how it was called and reports
what each test configures, so the logic runs without a GPU or a trained policy.

Run from the repository root: python3 bench/cross-platform/tests/test_native_eval_runner.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import evaluate, jobs, native_eval  # noqa: E402
from test_evaluate import FAKE_CONVERTER, executable, touch, write_job  # noqa: E402

TRACKS = jobs.load_tracks()
FINAL = TRACKS["eval"]["final"]
# Reads its configuration from the JSON file beside it: the two sides' mean scores, its exit status and the step at
# which each env's two copies diverged (-1 for never, the default). Prints what the harness prints, and keeps its
# arguments in the .argv file beside it.
STAND_IN = r'''#!/usr/bin/env python3
import json, sys
from pathlib import Path
cfg = json.loads(Path(__file__).with_suffix(".json").read_text())
args = sys.argv[1:]
Path(__file__).with_suffix(".argv").write_text(json.dumps(args))
def value(flag):
    return args[args.index(flag) + 1]
envs = int(value("--envs"))
if cfg["exit"] == 3:
    print(json.dumps({"tool": "breakout_parity", "mode": "native", "error": "nonfinite_logits", "side": "reference",
                      "env": 0, "env_step": 0, "eval_policy": value("--eval-policy")}))
    sys.exit(3)
if cfg["exit"]:
    sys.stderr.write("cannot open the policy\n")
    sys.exit(cfg["exit"])
diverged = cfg["diverged"] + [-1] * (envs - len(cfg["diverged"]))
with open(value("--episodes-csv"), "w") as f:
    f.write("env,reference_score,reference_steps,reference_truncated,native_score,native_steps,native_truncated,"
            "diverged_at\n")
    for i in range(envs):
        f.write(f"{i},1,10,0,1,10,0,{diverged[i]}\n")
def side(mean):
    return {"episodes": envs, "score_mean": mean, "score_sd": 1.0, "truncated": 0, "steps_mean": 10.0}
print(json.dumps({"tool": "breakout_parity", "backend": "metal", "mode": "native", "reference_build": "fma",
                  "device": "stand-in", "obs": "fp16",
                  "result": {"eval_policy": value("--eval-policy"), "policy_kind": "metalpuffer",
                             "max_steps": int(value("--max-steps")), "self_test": False, "steps_run": 10,
                             "reference": side(cfg["ref"]), "native": side(cfg["nat"]),
                             "paired": {"envs": envs, "never_diverged": diverged.count(-1),
                                        "mean_diff": cfg["nat"] - cfg["ref"], "sd_diff": 0.0}}}))
'''


def argument(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class NativeRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.converter = executable(self.root / "metalpuffer", FAKE_CONVERTER)
        self.evaluator = executable(self.root / "breakout_eval", "#!/bin/sh\nexit 0\n")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def metal_run(self, name: str = "tuned-s1") -> Path:
        run = self.root / "session" / name
        write_job(run, "metalpuffer", name)
        (run / "train.jsonl").write_text(json.dumps({"steps": 2_097_152}) + "\n")
        touch(run / "ck.000001048576", 1000.0)
        touch(run / "ck", 2000.0)
        return run

    def puffer_run(self, name: str = "tuned-s1") -> Path:
        run = self.root / "session" / name
        write_job(run, "pufferlib", name)
        for steps, mtime in ((1_048_576, 1000.0), (2_097_152, 2000.0)):
            touch(run / "checkpoints" / "breakout" / name / f"{steps:016d}.bin", mtime)
        return run

    def native(self, run: Path, host_engine: str, *, ref: float = 10.0, nat: float = 11.0, exit: int = 0,
               diverged: list[int] | None = None) -> dict | None:
        harness = executable(self.root / "harness", STAND_IN)
        (self.root / "harness.json").write_text(json.dumps({"ref": ref, "nat": nat, "exit": exit,
                                                            "diverged": diverged or []}))
        return native_eval.native_run(run, TRACKS, harness=harness, evaluator=self.evaluator,
                                      metalpuffer=self.converter, host_engine=host_engine)

    def play(self, run: Path, host_engine: str, **stand_in: object) -> dict:
        out = self.native(run, host_engine, **stand_in)  # type: ignore[arg-type]
        assert out is not None, f"{run.name}: nothing was played"
        return out

    def argv(self) -> list[str]:
        return json.loads((self.root / "harness.argv").read_text())

    def write_evals(self, run: Path, score_mean: float, evaluator_sha256: str) -> None:
        result = {"episodes": FINAL["envs"], "score_mean": score_mean, "score_sd": 1.0, "truncated": 0,
                  "steps_mean": 10.0}
        (run / "evals.json").write_text(json.dumps({"evaluator": {"sha256": evaluator_sha256},
                                                    "final_eval": {"file": "ck", "result": result}}))

    def test_a_metalpuffer_run_plays_its_final_checkpoint_with_the_final_protocol(self) -> None:
        run = self.metal_run()
        out = self.play(run, "metalpuffer")
        argv = self.argv()
        self.assertEqual(argument(argv, "--mode"), "native")
        self.assertEqual(argument(argv, "--eval-policy"), f"mpw:{run / 'ck'}.mpw")
        for flag, key in (("--envs", "envs"), ("--seed", "seed"), ("--max-steps", "max_steps")):
            self.assertEqual(argument(argv, flag), str(FINAL[key]))
        self.assertNotIn("--puffer-hidden", argv)
        self.assertEqual(out["protocol"], FINAL)
        self.assertEqual((out["checkpoint"]["file"], out["checkpoint"]["steps"]), ("ck", 2_097_152))
        self.assertEqual(out["checkpoint"]["sha256"], evaluate.sha256_file(run / "ck"))
        self.assertEqual(out["report"]["result"]["eval_policy"], "mpw:ck.mpw")  # no absolute path in the results
        self.assertEqual(json.loads((run / "native.json").read_text()), out)
        self.assertTrue((run / "native_episodes.csv").exists())
        self.assertFalse((run / "ck.mpw").exists())  # the conversion is a derived file

    def test_a_pufferlib_run_passes_its_policy_shape(self) -> None:
        run = self.puffer_run()
        out = self.play(run, "pufferlib")
        argv = self.argv()
        ck = run / "checkpoints" / "breakout" / "tuned-s1" / "0000000002097152.bin"
        self.assertEqual(argument(argv, "--eval-policy"), f"puffer:{ck}")
        self.assertEqual((argument(argv, "--puffer-hidden"), argument(argv, "--puffer-layers")), ("32", "4"))
        self.assertEqual(out["report"]["result"]["eval_policy"],
                         "puffer:checkpoints/breakout/tuned-s1/0000000002097152.bin")

    def test_a_run_of_the_other_platforms_engine_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.play(self.puffer_run(), "metalpuffer")
        with self.assertRaises(ValueError):
            self.play(self.metal_run("tuned-s2"), "pufferlib")

    def test_divergence_is_summarized_from_the_episodes(self) -> None:
        out = self.play(self.metal_run(), "metalpuffer", diverged=[5, -1, 9, 12])
        self.assertEqual(out["divergence"], {"envs": FINAL["envs"], "diverged": 3, "median_step": 9})

    def test_no_env_diverging_has_no_median_step(self) -> None:
        out = self.play(self.metal_run(), "metalpuffer")
        self.assertEqual(out["divergence"], {"envs": FINAL["envs"], "diverged": 0, "median_step": None})

    def test_the_reference_side_reproduces_this_machines_evaluation(self) -> None:
        run = self.metal_run()
        self.write_evals(run, 10.0, evaluate.sha256_file(self.evaluator))
        self.assertTrue(self.play(run, "metalpuffer", ref=10.0)["reference_matches_evaluator"])

    def test_a_reference_side_that_differs_from_this_machines_evaluation_stops_the_run(self) -> None:
        run = self.metal_run()
        self.write_evals(run, 10.5, evaluate.sha256_file(self.evaluator))
        with self.assertRaises(RuntimeError):
            self.play(run, "metalpuffer", ref=10.0)
        self.assertFalse((run / "native.json").exists())

    def test_an_evaluation_by_another_evaluator_build_is_not_compared(self) -> None:
        run = self.metal_run()
        self.write_evals(run, 10.5, "0" * 64)
        self.assertIsNone(self.play(run, "metalpuffer", ref=10.0)["reference_matches_evaluator"])

    def test_an_unscorable_policy_is_recorded_with_its_error(self) -> None:
        run = self.metal_run()
        out = self.play(run, "metalpuffer", exit=3)
        self.assertEqual(out["report"]["error"], "nonfinite_logits")
        self.assertEqual(out["report"]["eval_policy"], "mpw:ck.mpw")
        self.assertIsNone(out["divergence"])
        self.assertTrue((run / "native.json").exists())

    def test_a_failing_harness_stops_the_run(self) -> None:
        run = self.metal_run()
        with self.assertRaises(RuntimeError):
            self.play(run, "metalpuffer", exit=1)
        self.assertFalse((run / "native.json").exists())
        self.assertFalse((run / "ck.mpw").exists())

    def test_a_run_without_a_final_checkpoint_has_nothing_to_play(self) -> None:
        run = self.root / "session" / "tuned-s3"
        write_job(run, "metalpuffer", "tuned-s3")
        self.assertIsNone(self.native(run, "metalpuffer"))
        self.assertFalse((run / "native.json").exists())


if __name__ == "__main__":
    unittest.main()
