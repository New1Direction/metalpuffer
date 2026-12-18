"""Tests for compare.py on small synthetic sessions of both engines, so they run without a GPU.

Run from the repository root: python3 bench/cross-platform/tests/test_compare.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from functools import partial
from pathlib import Path

XP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(XP))

import compare  # noqa: E402

BATCH = 1 << 20
ROLLOUTS = 52  # 55,000,000 // BATCH: the budget at this batch is 54,525,952 steps
LAUNCH = 1000.0
STARTUP = 2.0


def job_json(run_dir: Path, engine: str, kind: str, seed: int, wall: float, config_args: tuple = ()) -> None:
    run_dir.mkdir(parents=True)
    job = {"job_id": run_dir.name, "kind": kind, "engine": engine, "seed": seed, "config_args": list(config_args),
           "batch": BATCH,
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


def metal_run(session: Path, kind: str, seed: int, sps: float, scores: list[float] | None = None,
              name: str | None = None, config_args: tuple = ()) -> None:
    run_dir = session / (name or f"{kind}-s{seed}")
    job_json(run_dir, "metalpuffer", kind, seed, wall=ROLLOUTS * BATCH / sps + STARTUP + 1.0, config_args=config_args)
    per_rollout_ms = 1000.0 * BATCH / sps  # 80% rollout, then GAE, training and synchronisation
    lines = [json.dumps({"iter": i, "steps": i * BATCH, "elapsed_s": i * BATCH / sps,
                         "rollout_ms": 0.8 * per_rollout_ms, "gae_ms": 0.0, "train_ms": 0.2 * per_rollout_ms,
                         "sync_ms": 0.0, "ep_return": 6.5}) for i in range(1, ROLLOUTS + 1)]
    (run_dir / "train.jsonl").write_text("\n".join(lines) + "\n")
    if scores:
        evals_json(run_dir, sps, scores)


def gpu_csv(run_dir: Path, wall: float) -> None:
    """The board sampler's file as run_cuda.py writes it: 10 Hz from a second before launch to a second after exit."""
    lines = ["# utc_offset_s=0 interval_ms=100 command=nvidia-smi",
             "host_time,power.draw,memory.used,utilization.gpu,temperature.gpu,clocks.sm"]
    lines += [f"{LAUNCH - 1.0 + k / 10:.6f},400.0,1500,90,70,2800" for k in range(int((wall + 2.0) * 10) + 1)]
    (run_dir / "gpu.csv").write_text("\n".join(lines) + "\n")


def cuda_run(session: Path, kind: str, seed: int, sps: float, scores: list[float] | None = None,
             board: bool = True) -> None:
    run_dir, wall = session / f"{kind}-s{seed}", ROLLOUTS * BATCH / sps + STARTUP + 1.0
    job_json(run_dir, "pufferlib", kind, seed, wall=wall)
    if board:
        gpu_csv(run_dir, wall)
    steps = [i * BATCH for i in range(1, ROLLOUTS + 1)]
    log = run_dir / "logs" / "breakout" / f"{run_dir.name}.ini"
    log.parent.mkdir(parents=True)
    interval = BATCH / sps  # one log entry per rollout: 60% rollout (model, env, copy), 40% training
    perf = {"perf/rollout": 0.6, "perf/eval_model": 0.3, "perf/eval_env": 0.25, "perf/eval_copy": 0.05,
            "perf/train": 0.4}
    log.write_text("# PufferLib log v1\n[train]\nreplay_ratio = 1.88528275\nminibatch_size = 524288\n\n"
                   "[metrics]\nagent_steps = " + ",".join(map(str, steps)) +
                   "\nuptime = " + ",".join(f"{s / sps:.6f}" for s in steps) + "\n" +
                   "".join(f"{k} = " + ",".join([f"{v * interval:.9f}"] * len(steps)) + "\n" for k, v in perf.items()))
    if scores:
        evals_json(run_dir, sps, scores)


def native_json(run_dir: Path, minus_evaluator: float) -> None:
    """native.json as runner/native_eval.py writes it: the native score is the evaluator's final score plus
    minus_evaluator, and 1,000 of the 1,024 envs diverged, at a median step of 3."""
    final = json.loads((run_dir / "evals.json").read_text())["final_eval"]["result"]["score_mean"]
    def side(mean: float) -> dict:
        return {"episodes": 1024, "score_mean": mean}
    (run_dir / "native.json").write_text(json.dumps({
        "report": {"result": {"reference": side(final), "native": side(final + minus_evaluator)}},
        "divergence": {"envs": 1024, "diverged": 1000, "median_step": 3}}))


def fill(session: Path, make, sps: float, native_shift: float | None = 0.0) -> None:
    """Four seeds of each arm; each Track C run has a native evaluation whose score is its evaluator's plus
    native_shift, give or take 0.5 (none when native_shift is None)."""
    for seed in range(101, 105):
        make(session, "track_a", seed, sps * (1 + seed / 1000))
        for kind in ("defaults", "tuned"):
            make(session, kind, seed, sps * 0.9, [5.0, 25.0 + seed % 3, 60.0, 110.0 + seed])
            if native_shift is not None:
                native_json(session / f"{kind}-s{seed}", native_shift + (0.5 if seed % 2 else -0.5))


def power_capture(start: float, end: float, milliwatts: int) -> str:
    """powermetrics text output from start to end in 250 ms samples, at a constant package power."""
    from datetime import datetime
    text, t = "Machine model: Mac16,10\n\n", start
    while t < end:
        stamp = datetime.fromtimestamp(int(t + 0.25)).astimezone().strftime("%a %b %e %H:%M:%S %Y %z")
        text += (f"*** Sampled system activity ({stamp}) (250.00ms elapsed) ***\n\n"
                 f"CPU Power: 0 mW\nGPU Power: {milliwatts} mW\nANE Power: 0 mW\n"
                 f"Combined Power (CPU + GPU + ANE): {milliwatts} mW\n\n")
        t += 0.25
    return text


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
                self.assertRegex(line, r"\| (measured|calculated|estimated|pending) \|$", line)
        board = [line for line in summary.splitlines() if "board energy" in line]
        self.assertEqual(len(board), 3)  # one row per arm
        self.assertTrue(all(line.endswith("| calculated |") for line in board), board)

    def test_each_arm_reports_where_its_time_goes_with_each_engine_label(self) -> None:
        fill(self.cuda, cuda_run, 40e6)
        got = compare.analyse(self.metal, self.cuda, n_boot=200)
        metal = got["metalpuffer"]["timing"]["track_a"]
        self.assertAlmostEqual(metal["rollout_share"]["median"], 0.8)
        puffer = got["pufferlib"]["timing"]["defaults"]
        self.assertAlmostEqual(puffer["rollout_share"]["median"], 0.6)
        self.assertAlmostEqual(puffer["replay_factor"]["median"], 1.5)  # int(1.885 x 2) = 3 minibatches of 2
        rows = compare.summary_markdown(got).splitlines()
        metal_rows = [r for r in rows if r.startswith("| MetalPuffer (M4), track_a: rollout time per rollout")]
        puffer_rows = [r for r in rows if r.startswith("| PufferLib (RTX 5090), track_a: rollout time per rollout")]
        self.assertEqual(len(metal_rows), 1)
        self.assertTrue(metal_rows[0].endswith("| measured |"), metal_rows)
        self.assertEqual(len(puffer_rows), 1)
        self.assertTrue(puffer_rows[0].endswith("| calculated |"), puffer_rows)
        for what in ("optimizer samples per second", "physics frames per second", "rollout rate"):
            self.assertTrue(any(what in r for r in rows), what)

    def test_cold_start_and_time_outside_the_engine_clock_are_reported_apart_from_the_steady_rate(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        timing = got["metalpuffer"]["timing"]
        self.assertAlmostEqual(timing["defaults"]["startup_s"]["median"], STARTUP)
        self.assertAlmostEqual(timing["track_a"]["non_training_s"]["median"], STARTUP + 1.0)
        self.assertNotIn("startup_s", timing["track_a"])  # no checkpoint to anchor the engine's clock on
        rows = [r for r in compare.summary_markdown(got).splitlines() if "flagged" not in r]
        cold = [r for r in rows if r.startswith("| MetalPuffer (M4), defaults: cold start")]
        self.assertEqual(len(cold), 1)
        self.assertTrue(cold[0].endswith("| calculated |"), cold)
        self.assertFalse(any(r.startswith("| MetalPuffer (M4), track_a: cold start") for r in rows))
        outside = [r for r in rows if "time outside the engine's clock" in r]
        self.assertEqual(len(outside), 3, outside)  # Track A, defaults and tuned
        self.assertTrue(all(r.endswith("| calculated |") for r in outside), outside)

    def test_the_secondary_time_to_each_primary_threshold_is_reported(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        arm = got["metalpuffer"]["arms"]["defaults"]
        self.assertEqual(arm["secondary_time"]["missing"], 0)
        primary = arm["thresholds"][0]["km_median"]["median"]
        self.assertAlmostEqual(arm["secondary_time"]["thresholds"][0]["km_median"]["median"], primary - STARTUP)
        rows = [r for r in compare.summary_markdown(got).splitlines()
                if r.startswith("| MetalPuffer (M4), defaults: reached 20, Kaplan-Meier median time from the engine's")]
        self.assertEqual(len(rows), 1, rows)
        self.assertTrue(rows[0].endswith("| calculated |"), rows)

    def test_each_arm_reports_the_training_return_its_engine_logged_last_as_measured(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        self.assertAlmostEqual(got["metalpuffer"]["arms"]["track_a"]["train_return_end"]["describe"]["mean"], 6.5)
        rows = [r for r in compare.summary_markdown(got).splitlines()
                if r.startswith("| MetalPuffer (M4), track_a: training return at the end")]
        self.assertEqual(len(rows), 1, rows)
        self.assertTrue(rows[0].endswith("| measured |"), rows)

    def test_a_resource_missing_from_every_run_is_reported_pending_not_dropped(self) -> None:
        fill(self.cuda, partial(cuda_run, board=False), 40e6)  # the board sampler failed throughout
        summary = compare.summary_markdown(compare.analyse(self.metal, self.cuda, n_boot=200))
        board = [line for line in summary.splitlines() if "board energy" in line]
        self.assertEqual(len(board), 3)
        self.assertTrue(all(line.endswith("| missing for all 4 runs | pending |") for line in board), board)

    def test_a_power_capture_adds_estimated_package_energy(self) -> None:
        capture = Path(self.tmp.name) / "power.txt"
        capture.write_text(power_capture(LAUNCH - 5.0, LAUNCH + 30.0, 10_000))
        got = compare.analyse(self.metal, None, n_boot=200, metal_power=capture)
        per_run = got["metalpuffer"]["per_run_resources"]["defaults-s101"]
        self.assertGreater(per_run["package_energy_j"], 0.0)
        self.assertIn("estimated", got["metalpuffer"]["power_capture"]["label"])
        rows = [line for line in compare.summary_markdown(got).splitlines() if "package energy" in line]
        self.assertTrue(rows)
        self.assertTrue(all(line.endswith("| estimated |") for line in rows))

    def test_charts_are_drawn_from_the_same_runs_with_cuda_pending(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        out = Path(self.tmp.name) / "charts"
        names = {p.name for p in compare.draw_charts(self.metal, None, got, out)}
        self.assertTrue({"sps.svg", "sps.csv", "return_vs_time.svg", "time_to_target.svg"} <= names, names)
        self.assertNotIn("energy.svg", names)  # no power capture and no CUDA board energy: nothing to draw
        drawn = sum(got["metalpuffer"]["arms"][arm]["n"] for arm in ("track_a", "defaults", "tuned"))
        self.assertEqual(len((out / "sps.csv").read_text().splitlines()) - 1, drawn)
        self.assertIn("pending", (out / "sps.svg").read_text())

    def test_a_size_sweep_session_adds_the_model_size_chart(self) -> None:
        sizes = Path(self.tmp.name) / "sizes"
        for hidden, sps in ((32, 20e6), (64, 12e6)):
            for seed in (301, 302):
                metal_run(sizes, "size", seed, sps, name=f"size-h{hidden:04d}-s{seed}",
                          config_args=("--hidden", str(hidden)))
        got = compare.analyse(self.metal, None, n_boot=200)
        out = Path(self.tmp.name) / "charts"
        names = {p.name for p in compare.draw_charts(self.metal, None, got, out, metal_sizes=sizes)}
        self.assertIn("model_size.svg", names)
        rows = (out / "model_size.csv").read_text().splitlines()[1:]
        self.assertEqual([r.split(",")[:3] for r in rows], [["metalpuffer", "32", "301"], ["metalpuffer", "32", "302"],
                                                             ["metalpuffer", "64", "301"], ["metalpuffer", "64", "302"]])

    def test_native_evaluations_are_described_and_compared_as_a_sensitivity_analysis(self) -> None:
        fill(self.cuda, cuda_run, 40e6)
        got = compare.analyse(self.metal, self.cuda, n_boot=200)
        native = got["metalpuffer"]["arms"]["tuned"]["native"]
        self.assertEqual(native["n"], 4)
        self.assertAlmostEqual(native["minus_evaluator"]["describe"]["mean"], 0.0)
        self.assertIn("welch", got["comparison"]["native_final_score"]["arms"]["tuned"])
        rows = compare.summary_markdown(got).splitlines()
        compared = [r for r in rows if r.startswith("| tuned: native final score, MetalPuffer - PufferLib")]
        self.assertEqual(len(compared), 1)
        self.assertIn("unadjusted", compared[0])
        self.assertTrue(compared[0].endswith("| calculated |"), compared)
        for what, label in (("native final score", "measured"), ("native minus evaluator final score", "calculated"),
                            ("share of envs never diverged", "measured"), ("median divergence step", "measured")):
            row = [r for r in rows if r.startswith(f"| MetalPuffer (M4), tuned: {what} |")]
            self.assertEqual(len(row), 1, what)
            self.assertTrue(row[0].endswith(f"| {label} |"), row)

    def test_native_evaluations_not_yet_run_are_pending(self) -> None:
        metal = Path(self.tmp.name) / "metal-no-native"
        fill(metal, metal_run, 20e6, native_shift=None)
        rows = compare.summary_markdown(compare.analyse(metal, None, n_boot=200)).splitlines()
        self.assertIn("| MetalPuffer (M4), tuned: native final score | pending | pending |", rows)
        self.assertFalse(any(r.startswith("| MetalPuffer (M4), track_a: native") for r in rows))

    def test_an_engine_whose_native_scores_differ_from_the_evaluator_is_marked_beside_its_evaluator_results(
            self) -> None:
        for seed in range(101, 105):  # only the tuned arm's native scores are lower
            native_json(self.metal / f"tuned-s{seed}", -5.0 + (0.5 if seed % 2 else -0.5))
        fill(self.cuda, cuda_run, 40e6)
        rows = compare.summary_markdown(compare.analyse(self.metal, self.cuda, n_boot=200)).splitlines()
        def marked(prefix: str) -> list[bool]:
            found = [r for r in rows if r.startswith(prefix)]
            self.assertTrue(found, prefix)
            return ["amendment 5" in r and "tuned" in r.split("|")[2] for r in found]
        self.assertEqual(marked("| MetalPuffer (M4), tuned: final score |"), [True])
        self.assertEqual(marked("| MetalPuffer (M4), defaults: final score |"), [True])  # every arm of the engine
        self.assertTrue(all(marked("| MetalPuffer (M4), defaults: reached")))
        self.assertTrue(all(marked("| defaults T=")))  # and the comparisons that use its evaluator scores
        self.assertTrue(all(marked("| defaults: final score, MetalPuffer - PufferLib")))
        self.assertEqual(marked("| PufferLib (RTX 5090), tuned: final score |"), [False])
        self.assertFalse(any(marked("| MetalPuffer (M4), track_a: steady_sps")))  # not evaluator-based
        self.assertFalse(any(marked("| tuned: native final score, MetalPuffer - PufferLib")))

    def flag(self, runs: list[str], gpu_overlap: list[str]) -> None:
        (self.metal / "flagged_runs.json").write_text(json.dumps({"amendment": 6, "rule": "launched before the cutoff",
                                                                  "runs": runs, "gpu_overlap": gpu_overlap}))

    def test_flagged_runs_are_also_left_out_of_every_metal_throughput_and_timing_result(self) -> None:
        for seed in (101, 102):  # the flagged runs are slower
            for kind in ("track_a", "tuned"):
                for path in sorted((self.metal / f"{kind}-s{seed}").iterdir(), reverse=True):
                    path.unlink()
                (self.metal / f"{kind}-s{seed}").rmdir()
            metal_run(self.metal, "track_a", seed, 10e6)
            metal_run(self.metal, "tuned", seed, 9e6, [5.0, 25.0, 60.0, 110.0 + seed])
            native_json(self.metal / f"tuned-s{seed}", 0.5 if seed % 2 else -0.5)
        self.flag(["track_a-s101", "track_a-s102", "tuned-s101", "tuned-s102"], ["tuned-s102"])
        fill(self.cuda, cuda_run, 40e6)
        got = compare.analyse(self.metal, self.cuda, n_boot=200)
        flagged = got["metalpuffer"]["flagged"]
        self.assertEqual((flagged["runs"], flagged["gpu_overlap"]), (["track_a-s101", "track_a-s102", "tuned-s101",
                                                                      "tuned-s102"], ["tuned-s102"]))
        kept = flagged["without"]["arms"]["track_a"]["rates"]["steady_sps"]["describe"]
        self.assertEqual(kept["n"], 2)
        self.assertAlmostEqual(kept["mean"], 20e6 * (1 + 103.5 / 1000), delta=1.0)
        self.assertEqual(got["metalpuffer"]["arms"]["track_a"]["n"], 4)  # the primary analysis keeps every run
        ratio = flagged["without"]["comparison"]["throughput"]["steady_sps"]["ratio_of_means"]
        self.assertGreater(ratio, got["comparison"]["throughput"]["steady_sps"]["ratio_of_means"])
        self.assertIn("time_to_threshold", flagged["without"]["comparison"])
        self.assertNotIn("final_score", flagged["without"]["comparison"])
        rows = [r for r in compare.summary_markdown(got).splitlines() if "without the 4 flagged runs" in r]
        self.assertTrue(any(r.startswith("| MetalPuffer (M4), track_a: steady_sps") for r in rows), rows)
        self.assertTrue(any(r.startswith("| Track A steady_sps: MetalPuffer / PufferLib") and "unadjusted" in r
                            for r in rows), rows)
        self.assertTrue(any(r.startswith("| tuned T=") for r in rows), rows)
        self.assertTrue(any(r.startswith("| MetalPuffer (M4), tuned: reached 20, Kaplan-Meier median time from the "
                                         "engine's") for r in rows), rows)
        self.assertFalse(any("final score" in r for r in rows), rows)

    def test_a_flagged_run_that_is_not_in_the_session_is_refused(self) -> None:
        self.flag(["track_a-s999"], [])
        with self.assertRaisesRegex(SystemExit, "track_a-s999"):
            compare.analyse(self.metal, None, n_boot=200)

    def test_the_analysis_is_strict_json(self) -> None:
        got = compare.analyse(self.metal, None, n_boot=200)
        json.loads(json.dumps(compare.strict(got), allow_nan=False))

    def test_a_session_with_a_different_steady_state_fraction_is_refused(self) -> None:
        tracks = json.loads((XP / "configs" / "tracks.json").read_text())
        (self.metal / "tracks.json").write_text(json.dumps({**tracks, "steady_state_from_fraction": 0.2}))
        with self.assertRaisesRegex(SystemExit, "steady_state_from_fraction"):
            compare.analyse(self.metal, None, n_boot=200)


def lose_times(session: Path) -> None:
    """Plan amendment 11: a copy truncated every checkpoint file time in the session to its whole second, and the
    session says so."""
    for path in session.glob("*/evals.json"):
        evals = json.loads(path.read_text())
        for ck in evals["checkpoints"]:
            ck["mtime"] = float(int(ck["mtime"]))
        path.write_text(json.dumps(evals))
    (session / "times_lost.json").write_text(json.dumps({"amendment": 11, "reason": "copied by rsync"}))


def table_rows(summary: str) -> list[str]:
    return [line for line in summary.splitlines()
            if line.startswith("| ") and not line.startswith("| Metric") and not line.startswith("| ---")]


def fill_cuda_reaching_early(session: Path) -> None:
    """fill()'s CUDA runs at 36M steps/s, with scores that reach every primary threshold before the last checkpoint.
    (A threshold first reached at a run's last checkpoint has its upper bound at the run's exit, the RMST horizon.)"""
    for seed in range(101, 105):
        cuda_run(session, "track_a", seed, 40e6 * (1 + seed / 1000))
        for kind in ("defaults", "tuned"):
            cuda_run(session, kind, seed, 36e6, [5.0, 25.0 + seed % 3, 110.0, 120.0 + seed])
            native_json(session / f"{kind}-s{seed}", 0.5 if seed % 2 else -0.5)


class LostTimesTest(unittest.TestCase):
    """Plan amendment 11. The CUDA runs train at 36M steps/s, so their clocks read 0.757 s at the second checkpoint
    (score 25), 1.136 s at the third (110) and 1.515 s at the end; each run lasts 4.515 s, so 3 s of it are outside
    its clock."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.slow, self.close, self.cuda = root / "slow", root / "close", root / "cuda"
        fill(self.slow, metal_run, 2e6)  # MetalPuffer far behind PufferLib under either bound
        fill_cuda_reaching_early(self.cuda)
        lose_times(self.cuda)

    def test_time_to_threshold_is_compared_on_the_engine_clock(self) -> None:
        got = compare.analyse(self.slow, self.cuda, n_boot=200)
        self.assertEqual(got["comparison"]["time_basis"], "engine")
        rows = table_rows(compare.summary_markdown(got))
        for row in rows:
            self.assertRegex(row, r"\| (measured|calculated|estimated) \|$", row)  # nothing is pending
        clock = [r for r in rows if "reached 20, Kaplan-Meier median engine-clock time" in r]
        self.assertEqual(len(clock), 4, clock)  # two arms of each engine
        self.assertIn("| PufferLib (RTX 5090), defaults: reached 20, Kaplan-Meier median engine-clock time | 4/4, "
                      "median 0.757 s | calculated |", rows)
        tested = [r for r in rows if r.startswith("| defaults T=20: RMST") and "engine clock" in r]
        self.assertEqual(len(tested), 1, tested)
        self.assertIn("Holm p", tested[0])

    def test_pufferlib_s_launch_to_threshold_is_two_bounds_marked_as_reconstructed(self) -> None:
        got = compare.analyse(self.slow, self.cuda, n_boot=200)
        rows = table_rows(compare.summary_markdown(got))
        self.assertIn("| PufferLib (RTX 5090), defaults: reached 20, Kaplan-Meier median time from launch, reconstructed "
                      "(amendment 11) | 4/4, median between 0.757 s and 3.76 s | calculated |", rows)
        measured = [r for r in rows if r.startswith("| MetalPuffer (M4), defaults: reached 20, Kaplan-Meier median time |")]
        self.assertEqual(len(measured), 1, measured)  # MetalPuffer's row is as it was
        bounds = [r for r in rows if r.startswith("| defaults T=20: RMST") and "launch to threshold" in r]
        self.assertEqual(len(bounds), 2, bounds)
        self.assertIn("lower bound, which favours PufferLib", bounds[0])
        self.assertIn("upper bound", bounds[1])
        self.assertTrue(all("unadjusted" in r and "Holm" not in r for r in bounds), bounds)

    def test_the_cold_start_of_a_lost_arm_is_not_measurable(self) -> None:
        got = compare.analyse(self.slow, self.cuda, n_boot=200)
        rows = [r for r in table_rows(compare.summary_markdown(got))
                if r.startswith("| PufferLib (RTX 5090), defaults: cold start")]
        self.assertEqual(len(rows), 1, rows)
        self.assertIn("not measurable", rows[0])
        self.assertIsNone(got["pufferlib"]["per_run_timing"]["defaults-s101"]["startup_s"])

    def test_the_whole_seconds_that_survived_are_checked_against_the_reconstruction(self) -> None:
        got = compare.analyse(self.slow, self.cuda, n_boot=200)
        rows = table_rows(compare.summary_markdown(got))
        self.assertIn("| PufferLib (RTX 5090), defaults: runs whose whole-second file times fit the reconstruction "
                      "(amendment 11) | 4/4 | calculated |", rows)
        # the file second changes between the second and third checkpoints, 0.379 s of clock apart
        width = [r for r in rows if r.startswith("| PufferLib (RTX 5090), defaults: width of the offset window")]
        self.assertEqual(len(width), 1, width)
        self.assertIn("median 0.379 s", width[0])

    def test_whole_seconds_that_do_not_fit_are_named(self) -> None:
        path = self.cuda / "defaults-s101" / "evals.json"
        evals = json.loads(path.read_text())
        for ck in evals["checkpoints"]:
            ck["mtime"] = 1009.0  # nine seconds after the launch of a run that lasted 4.5 s
        path.write_text(json.dumps(evals))
        got = compare.analyse(self.slow, self.cuda, n_boot=200)
        self.assertIn("| PufferLib (RTX 5090), defaults: runs whose whole-second file times fit the reconstruction "
                      "(amendment 11) | 3/4 (not defaults-s101) | calculated |",
                      table_rows(compare.summary_markdown(got)))

    def test_the_decision_rule_passes_when_no_conclusion_differs_between_the_bounds(self) -> None:
        got = compare.analyse(self.slow, self.cuda, n_boot=200)
        self.assertEqual(compare.rule_changes(got), [])
        self.assertIn("| Amendment 11's decision rule: conclusions that differ between the two bounds | none of the 30 "
                      "checked | calculated |", table_rows(compare.summary_markdown(got)))

    def run_main(self, metal: Path) -> tuple[int, Path]:
        out = Path(self.tmp.name) / "out"
        code = compare.main(["--metal", str(metal), "--cuda", str(self.cuda), "--out", str(out), "--n-boot", "200"])
        return code, out

    def test_the_script_succeeds_when_the_rule_passes(self) -> None:
        code, out = self.run_main(self.slow)
        self.assertEqual(code, 0)
        self.assertTrue((out / "summary.md").exists())

    def test_a_conclusion_that_differs_between_the_bounds_stops_the_script(self) -> None:
        # At 18M steps/s MetalPuffer reaches 20 at 3.51 s from launch: after PufferLib's lower bound (0.757 s) and
        # before its upper (3.76 s).
        fill(self.close, metal_run, 20e6)
        code, out = self.run_main(self.close)
        self.assertEqual(code, compare.RULE_EXIT)
        got = json.loads((out / "analysis.json").read_text())  # kept, to show what changed
        changes = compare.rule_changes(got)
        self.assertTrue(any(c.startswith("defaults T=20: smaller_km_median is pufferlib at the lower bound and "
                                         "metalpuffer at the upper") for c in changes), changes)
        summary = (out / "summary.md").read_text()
        self.assertIn("Not to be reported", summary.splitlines()[2])
        self.assertIn("defaults T=20: smaller_km_median", summary)

    def test_measured_times_are_reported_as_before(self) -> None:
        fill(self.close, metal_run, 20e6)
        measured = Path(self.tmp.name) / "measured"
        fill(measured, cuda_run, 40e6)
        got = compare.analyse(self.close, measured, n_boot=200)
        self.assertEqual(got["comparison"]["time_basis"], "primary")
        self.assertEqual(compare.rule_changes(got), [])
        summary = compare.summary_markdown(got)
        self.assertNotIn("amendment 11", summary.lower())
        self.assertNotIn("Not to be reported", summary)


if __name__ == "__main__":
    unittest.main()
