"""Tests for compare.py on small synthetic sessions of both engines, so they run without a GPU.

Run from the repository root: python3 bench/cross-platform/tests/test_compare.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XP))

import compare  # noqa: E402

BATCH = 1 << 20
ROLLOUTS = 52  # 55,000,000 // BATCH: the budget at this batch is 54,525,952 steps
LAUNCH = 1000.0
STARTUP = 2.0


def job_json(run_dir: Path, engine: str, kind: str, seed: int, wall: float) -> None:
    run_dir.mkdir(parents=True)
    job = {"job_id": run_dir.name, "kind": kind, "engine": engine, "seed": seed, "config_args": [], "batch": BATCH,
           "checkpoints": kind != "track_a", "wall_limit_s": 3600.0, "policy": {}}
    record = {"launch_wall": LAUNCH, "exit_wall": LAUNCH + wall, "wall_s": wall, "returncode": 0, "user_cpu_s": 5.0,
              "sys_cpu_s": 1.0, "max_rss_bytes": 1 << 28, "peak_footprint_bytes": 3 << 30 if engine == "metalpuffer"
              else None, "timed_out": False, "killed_reason": None}
    (run_dir / "job.json").write_text(json.dumps({"job": job, "record": record}))


def evals_json(run_dir: Path, sps: float, scores: list[float]) -> None:
    every = ROLLOUTS // len(scores)
    cks = [{"file": f"ck.{k * every * BATCH:012d}", "steps": k * every * BATCH, "final": k == len(scores),
            "mtime": LAUNCH + STARTUP + k * every * BATCH / sps, "bytes": 1, "sha256": "0" * 64,
            "curve": {"score_mean": score}} for k, score in enumerate(scores, start=1)]
    final = {"file": cks[-1]["file"], "steps": cks[-1]["steps"], "result": {"score_mean": scores[-1] + 1.0}}
    (run_dir / "evals.json").write_text(json.dumps({"checkpoints": cks, "final_eval": final}))


def metal_run(session: Path, kind: str, seed: int, sps: float, scores: list[float] | None = None) -> None:
    run_dir = session / f"{kind}-s{seed}"
    job_json(run_dir, "metalpuffer", kind, seed, wall=ROLLOUTS * BATCH / sps + STARTUP + 1.0)
    lines = [json.dumps({"iter": i, "steps": i * BATCH, "elapsed_s": i * BATCH / sps}) for i in range(1, ROLLOUTS + 1)]
    (run_dir / "train.jsonl").write_text("\n".join(lines) + "\n")
    if scores:
        evals_json(run_dir, sps, scores)


def cuda_run(session: Path, kind: str, seed: int, sps: float, scores: list[float] | None = None) -> None:
    run_dir = session / f"{kind}-s{seed}"
    job_json(run_dir, "pufferlib", kind, seed, wall=ROLLOUTS * BATCH / sps + STARTUP + 1.0)
    steps = [i * BATCH for i in range(1, ROLLOUTS + 1)]
    log = run_dir / "logs" / "breakout" / f"{run_dir.name}.ini"
    log.parent.mkdir(parents=True)
    log.write_text("# PufferLib log v1\n\n[metrics]\nagent_steps = " + ",".join(map(str, steps)) +
                   "\nuptime = " + ",".join(f"{s / sps:.6f}" for s in steps) + "\n")
    if scores:
        evals_json(run_dir, sps, scores)


def fill(session: Path, make, sps: float) -> None:
    for seed in range(101, 105):
        make(session, "track_a", seed, sps * (1 + seed / 1000))
        for kind in ("defaults", "tuned"):
            make(session, kind, seed, sps * 0.9, [5.0, 25.0 + seed % 3, 60.0, 110.0 + seed])


class CompareTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.metal, self.cuda = Path(self.tmp.name) / "metal", Path(self.tmp.name) / "cuda"
        fill(self.metal, metal_run, 20e6)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_metal_alone_is_described_and_every_comparison_is_pending(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        self.assertEqual(got["comparison"]["status"], "pending")
        self.assertEqual(got["pufferlib"]["status"], "pending")
        self.assertEqual(got["metalpuffer"]["arms"]["defaults"]["n"], 4)
        steady = got["metalpuffer"]["arms"]["track_a"]["rates"]["steady_sps"]["describe"]["mean"]
        self.assertAlmostEqual(steady, 20e6 * (1 + 102.5 / 1000), delta=1.0)
        summary = compare.summary_markdown(got)
        self.assertIn("| PufferLib (RTX 5090): every measurement | pending | pending |", summary)
        self.assertIn("pending", summary)

    def test_both_engines_are_compared_and_every_number_is_labelled(self) -> None:
        fill(self.cuda, cuda_run, 40e6)
        got = compare.analyse(self.metal, self.cuda, n_boot=200)
        self.assertEqual(got["comparison"]["status"], "calculated")
        ratio = got["comparison"]["throughput"]["steady_sps"]["ratio_of_means"]
        self.assertAlmostEqual(ratio, 0.5, places=6)
        summary = compare.summary_markdown(got)
        self.assertNotIn("pending", summary)
        for line in summary.splitlines():
            if line.startswith("| ") and not line.startswith("| Metric") and not line.startswith("| ---"):
                self.assertRegex(line, r"\| (measured|calculated|pending) \|$", line)

    def test_the_analysis_is_strict_json(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        json.loads(json.dumps(compare.strict(got), allow_nan=False))

    def test_a_session_with_a_different_steady_state_fraction_is_refused(self) -> None:
        tracks = json.loads((XP / "configs" / "tracks.json").read_text())
        (self.metal / "tracks.json").write_text(json.dumps({**tracks, "steady_state_from_fraction": 0.2}))
        with self.assertRaisesRegex(SystemExit, "steady_state_from_fraction"):
            compare.analyse(self.metal, None, n_boot=200)


if __name__ == "__main__":
    unittest.main()
