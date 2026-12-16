"""Plays each run's final checkpoint in its own engine's env, on this machine's GPU, and writes native.json beside the
run's evals.json (BENCHMARK_PLAN.md, amendment 5).

Usage (from the repository root):
  python3 -m runner.native_eval RUN_DIR [RUN_DIR ...] [--workers N] [--harness PATH]
  (run with PYTHONPATH=bench/cross-platform)

The tool is the parity harness's fma build in --mode native: breakout_parity_fma on the Mac, where MetalPuffer's runs
play the Metal port, and breakout_parity_cuda_fma on an NVIDIA machine, where PufferLib's runs play breakout.cu. Each
env is also played in the reference env, paired, with the evaluator's draws, under the final-score protocol of
tracks.json. The harness's reference side is the evaluator's reference build, so where the run's evals.json was made
on this machine by this evaluator build, the two must report the same episodes; a mismatch stops the run.

A policy whose logits are not all finite has no score, as in the evaluator: native.json records the harness's report
with its "error". Each run's per-env episodes are kept in native_episodes.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import evaluate, jobs, sums  # noqa: E402

XP = evaluate.XP
REPO = evaluate.REPO
HOST_ENGINE = "metalpuffer" if sys.platform == "darwin" else "pufferlib"
HARNESS = XP / "build" / ("breakout_parity_fma" if HOST_ENGINE == "metalpuffer" else "breakout_parity_cuda_fma")
HARNESS_NONFINITE = 3  # the harness's exit status for a policy whose logits are not all finite
# The evaluator's summary of a protocol run, which the harness's reference side must reproduce exactly. The SD is left
# out: its sum of squares depends on the order the episodes are added in.
REFERENCE_KEYS = ("episodes", "score_mean", "truncated", "steps_mean")


def _final_checkpoint(run_dir: Path, job: dict) -> evaluate.Checkpoint | None:
    cks = (evaluate.metalpuffer_checkpoints(run_dir) if job["engine"] == "metalpuffer"
           else evaluate.pufferlib_checkpoints(run_dir, job["job_id"]))
    return next((ck for ck in cks if ck.final), None)


def _policy(engine: str, ck: evaluate.Checkpoint, policy: dict) -> tuple[str, list[str]]:
    """The --eval-policy spec, as the evaluator's --policy, and the options that go with it."""
    if engine == "metalpuffer":
        return f"mpw:{ck.path}.mpw", []
    return f"puffer:{ck.path}", ["--puffer-hidden", str(policy["hidden_size"]), "--puffer-layers",
                                 str(policy["num_layers"])]


def _play(harness: Path, spec: str, options: list[str], protocol: dict, csv_path: Path) -> dict:
    if protocol["episodes_per_env"] != 1:
        raise ValueError("native mode plays one episode per env, so the protocol must too")
    cmd = [str(harness), "--mode", "native", "--eval-policy", spec, *options, "--envs", str(protocol["envs"]),
           "--seed", str(protocol["seed"]), "--max-steps", str(protocol["max_steps"]), "--episodes-csv",
           str(csv_path)]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if done.returncode not in (0, HARNESS_NONFINITE):
        raise RuntimeError(f"the harness failed on {spec}: {done.stderr.strip()}")
    report = json.loads(done.stdout)
    if done.returncode == HARNESS_NONFINITE and report.get("error") != "nonfinite_logits":
        raise RuntimeError(f"harness exit {HARNESS_NONFINITE} on {spec} without a non-finite report: {report}")
    return report


def _scrubbed(report: dict, spec: str, shown: str) -> dict:
    """The report with the policy's absolute path replaced by the checkpoint's path inside the run."""
    out = json.loads(json.dumps(report).replace(json.dumps(spec)[1:-1], shown))
    return out


def divergence(csv_path: Path) -> dict:
    """How many envs' two copies diverged, and the median step after which they did (None if none did)."""
    with csv_path.open(newline="") as f:
        steps = [int(row["diverged_at"]) for row in csv.DictReader(f)]
    diverged = sorted(s for s in steps if s >= 0)
    return {"envs": len(steps), "diverged": len(diverged),
            "median_step": statistics.median_low(diverged) if diverged else None}


def _matches_evaluation(run_dir: Path, report: dict, evaluator: Path) -> bool | None:
    """Whether the reference side reproduces the run's final evaluation; None when that evaluation is missing or
    was made by another evaluator build (another machine)."""
    path = run_dir / "evals.json"
    if not path.exists() or "result" not in report:
        return None
    evals = json.loads(path.read_text())
    final = evals.get("final_eval")
    if final is None or evals.get("evaluator", {}).get("sha256") != evaluate.sha256_file(evaluator):
        return None
    reference, evaluated = report["result"]["reference"], final["result"]
    return all(reference.get(k) == evaluated.get(k) for k in REFERENCE_KEYS)


def native_run(run_dir: Path, tracks: dict, *, harness: Path = HARNESS, evaluator: Path = evaluate.EVALUATOR,
               metalpuffer: Path = evaluate.METALPUFFER, host_engine: str = HOST_ENGINE) -> dict | None:
    """Plays the run's final checkpoint natively and writes native.json; None if the run has no final checkpoint."""
    job = json.loads((run_dir / "job.json").read_text())["job"]
    engine = job["engine"]
    if engine != host_engine:
        raise ValueError(f"{run_dir.name}: a {engine} run plays natively on its own platform, not this one "
                         f"({host_engine})")
    ck = _final_checkpoint(run_dir, job)
    if ck is None:
        return None
    spec, options = _policy(engine, ck, job.get("policy", {}))
    csv_path = run_dir / "native_episodes.csv"
    try:
        if engine == "metalpuffer":
            evaluate._convert(ck, metalpuffer)
        report = _play(harness, spec, options, tracks["eval"]["final"], csv_path)
    finally:
        Path(f"{ck.path}.mpw").unlink(missing_ok=True)
    shown = spec.replace(str(ck.path), str(ck.path.relative_to(run_dir)))
    matches = _matches_evaluation(run_dir, report, evaluator)
    if matches is False:
        raise RuntimeError(f"{run_dir.name}: the harness's reference side does not reproduce the evaluator's final "
                           f"score on this machine")
    out = {"run": job["job_id"], "engine": engine, "protocol": tracks["eval"]["final"],
           "checkpoint": {"file": str(ck.path.relative_to(run_dir)), "steps": ck.steps,
                          "sha256": evaluate.sha256_file(ck.path)},
           "harness": {"file": evaluate._display(harness), "sha256": evaluate.sha256_file(harness)},
           "report": _scrubbed(report, spec, shown),
           "divergence": divergence(csv_path) if "result" in report else None,
           "reference_matches_evaluator": matches}
    tmp = run_dir / "native.json.tmp"  # written whole, then renamed
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, run_dir / "native.json")
    return out


def summary_line(run_dir: Path, out: dict | None) -> str:
    """One line on a run's native evaluation."""
    if out is None:
        return f"{run_dir.name}: no final checkpoint"
    result = out["report"].get("result")
    if result is None:
        return f"{run_dir.name}: no score (non-finite policy)"
    return (f"{run_dir.name}: native {result['native']['score_mean']:.3f}, reference "
            f"{result['reference']['score_mean']:.3f}, {out['divergence']['diverged']} of "
            f"{out['divergence']['envs']} envs diverged")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--harness", type=Path, default=HARNESS)
    parser.add_argument("--evaluator", type=Path, default=evaluate.EVALUATOR)
    parser.add_argument("--metalpuffer", type=Path, default=evaluate.METALPUFFER)
    args = parser.parse_args()
    tracks = jobs.load_tracks()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        outs = list(pool.map(lambda r: native_run(r, tracks, harness=args.harness, evaluator=args.evaluator,
                                                  metalpuffer=args.metalpuffer), args.runs))
    for run_dir, out in zip(args.runs, outs):
        print(summary_line(run_dir, out))
    for root in sorted({sealed for r in args.runs if (sealed := evaluate._sealed_root(r)) is not None}):
        sums.reseal(root)
        print(f"{root}: seal extended to the native evaluations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
