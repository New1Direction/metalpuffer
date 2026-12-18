"""Evaluates a run's checkpoints with the independent evaluator (eval/breakout_eval) and writes evals.json.

Usage (from the repository root):
  python3 -m runner.evaluate RUN_DIR [RUN_DIR ...] [--until-crossing] [--workers N] [--prune]
  (run with PYTHONPATH=bench/cross-platform, or through run_metal.py / run_cuda.py)

Modes:
  all             every checkpoint with the curve protocol, and the final checkpoint with the final protocol
  until-crossing  Track B: checkpoints in step order, in parallel batches, stopping after the batch where the mean
                  score first reaches the tuning threshold; if none does, every checkpoint, so the last one
                  ranks the trial

--prune keeps only the final checkpoint and the first to reach the threshold, after recording every checkpoint's
SHA-256, size and modification time. It also removes the converted .mpw files, which can be remade.

A checkpoint whose policy gives non-finite logits (a diverged network) has no score: its evaluation is recorded as
the evaluator reports it, with an "error" and no "score_mean", and it never reaches a threshold. Any other evaluator
failure stops the evaluation.

A checkpoint's time is the one its runner recorded in job.json when the run ended, on the machine that ran it (plan
amendment 11): a copy can change a file's time. A run recorded before that amendment has no recorded times, and its
files' own are used. evals.json says which in "time_source".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
REPO = XP.parent.parent
EVALUATOR = XP / "build" / "breakout_eval"
METALPUFFER = REPO / "metalpuffer"
MP_PERIODIC = re.compile(r"^ck\.(\d{12})$")
PUFFER_CKPT = re.compile(r"^(\d{16})\.bin$")
EVALUATOR_KEYS_DROPPED = ("policy",)  # an absolute path into the runs directory; the checkpoint name replaces it
EVALUATOR_NONFINITE = 3  # breakout_eval's exit status for a policy whose logits are not all finite
TIMES_KEY = "checkpoint_times"  # in job.json: each checkpoint file's st_mtime_ns when the run ended (amendment 11)
RECORDED, FROM_FILE = "recorded", "file"  # evals.json's time_source: job.json's times, or the files' own

sys.path.insert(0, str(XP))
from runner import jobs, logs, sums  # noqa: E402


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    steps: int
    mtime: float  # seconds since the epoch, from st_mtime_ns: the recorded one, or else the file's own
    final: bool


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _metalpuffer_periodic(run_dir: Path) -> dict[Path, int]:
    """MetalPuffer's periodic checkpoint files in a run directory, each with the steps its name gives."""
    return {p: int(m.group(1)) for p in run_dir.iterdir() if (m := MP_PERIODIC.match(p.name))}


def _pufferlib_files(run_dir: Path, run_id: str, env: str = "breakout") -> dict[Path, int]:
    """PufferLib's checkpoint files of a run, in its own layout, each with the steps its name gives; none when the
    run kept no checkpoints."""
    ck_dir = run_dir / "checkpoints" / env / run_id
    if not ck_dir.is_dir():
        return {}
    return {p: int(m.group(1)) for p in ck_dir.iterdir() if (m := PUFFER_CKPT.match(p.name))}


def checkpoint_times(run_dir: Path, engine: str, job_id: str) -> dict[str, int]:
    """Every checkpoint file of a run, by its path in the run directory, with its st_mtime_ns. The runner records
    this in job.json (TIMES_KEY) when the run ends, so it reads only the files, never the engine's log."""
    if engine == "metalpuffer":
        final = run_dir / "ck"
        files = [*_metalpuffer_periodic(run_dir), *([final] if final.exists() else [])]
    elif engine == "pufferlib":
        files = list(_pufferlib_files(run_dir, job_id))
    else:
        raise ValueError(f"{engine}: not an engine whose checkpoint files are known")
    return {str(p.relative_to(run_dir)): os.stat(p).st_mtime_ns for p in sorted(files)}


def recorded_times(info: dict) -> dict[str, int] | None:
    """The checkpoint times in a run's job.json; None for a run recorded before plan amendment 11."""
    times = info.get(TIMES_KEY)
    if times is not None and not isinstance(times, dict):
        raise ValueError(f"job.json's {TIMES_KEY} is not a table of file times: {times!r}")
    return times


def _mtime(path: Path, run_dir: Path, times: dict[str, int] | None) -> float:
    """A checkpoint's time in seconds: the recorded one when the run has recorded times, else the file's own."""
    if times is None:
        return os.stat(path).st_mtime_ns / 1e9
    name = str(path.relative_to(run_dir))
    if name not in times:
        raise ValueError(f"{run_dir}: the checkpoint {name} has no recorded time ({TIMES_KEY} in job.json)")
    return times[name] / 1e9


def _last_logged_steps(run_dir: Path) -> int | None:
    log = run_dir / "train.jsonl"
    if not log.exists():
        return None
    records = logs.read_jsonl(log).records
    return int(records[-1]["steps"]) if records and "steps" in records[-1] else None


def _with_final(found: list[Checkpoint]) -> list[Checkpoint]:
    """Sorted by steps; one entry per step count (the earliest file, since both hold the same weights); the last
    is marked final."""
    by_steps: dict[int, Checkpoint] = {}
    for ck in sorted(found, key=lambda c: (c.steps, c.mtime)):
        if ck.steps in by_steps:
            kept = by_steps[ck.steps]
            by_steps[ck.steps] = replace(kept, final=kept.final or ck.final)
        else:
            by_steps[ck.steps] = ck
    ordered = [by_steps[s] for s in sorted(by_steps)]
    if ordered:
        ordered[-1] = replace(ordered[-1], final=True)
    return ordered


def metalpuffer_checkpoints(run_dir: Path, times: dict[str, int] | None = None) -> list[Checkpoint]:
    """A MetalPuffer run's checkpoints. `times` is the run's recorded file times (checkpoint_times); without it each
    file's own time is read."""
    found = [Checkpoint(p, steps, _mtime(p, run_dir, times), False)
             for p, steps in _metalpuffer_periodic(run_dir).items()]
    final = run_dir / "ck"
    if final.exists():
        steps = _last_logged_steps(run_dir)
        if steps is None:
            raise ValueError(f"{run_dir}: final checkpoint but no train.jsonl to say how many steps it holds")
        found.append(Checkpoint(final, steps, _mtime(final, run_dir, times), True))
    return _with_final(found)


def pufferlib_checkpoints(run_dir: Path, run_id: str, env: str = "breakout",
                          times: dict[str, int] | None = None) -> list[Checkpoint]:
    """A PufferLib run's checkpoints. `times` is the run's recorded file times (checkpoint_times); without it each
    file's own time is read."""
    return _with_final([Checkpoint(p, steps, _mtime(p, run_dir, times), False)
                        for p, steps in _pufferlib_files(run_dir, run_id, env).items()])


def _policy_args(engine: str, ck: Checkpoint, policy: dict) -> list[str]:
    if engine == "metalpuffer":
        return ["--policy", f"mpw:{ck.path}.mpw"]
    return ["--policy", f"puffer:{ck.path}", "--puffer-hidden", str(policy["hidden_size"]),
            "--puffer-layers", str(policy["num_layers"])]


def _convert(ck: Checkpoint, metalpuffer: Path) -> None:
    out = Path(f"{ck.path}.mpw")
    if out.exists():
        return
    subprocess.run([str(metalpuffer), "--convert", str(ck.path), str(out)], cwd=REPO, check=True,
                   capture_output=True, timeout=600)


def evaluate_one(evaluator: Path, engine: str, ck: Checkpoint, policy: dict, protocol: dict) -> dict:
    cmd = [str(evaluator), *_policy_args(engine, ck, policy), "--envs", str(protocol["envs"]),
           "--episodes-per-env", str(protocol["episodes_per_env"]), "--seed", str(protocol["seed"]),
           "--max-steps", str(protocol["max_steps"])]
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if done.returncode not in (0, EVALUATOR_NONFINITE):
        raise RuntimeError(f"evaluator failed on {ck.path}: {done.stderr.strip()}")
    result = json.loads(done.stdout)
    if done.returncode == EVALUATOR_NONFINITE and (result.get("error") != "nonfinite_logits" or "score_mean" in result):
        raise RuntimeError(f"evaluator exit {EVALUATOR_NONFINITE} on {ck.path} without a non-finite report: {result}")
    return {k: v for k, v in result.items() if k not in EVALUATOR_KEYS_DROPPED}


def score(result: dict) -> float | None:
    """A curve or final evaluation's mean score, or None when the policy could not be scored."""
    return result.get("score_mean")


def _reaches(result: dict, threshold: float) -> bool:
    value = score(result)
    return value is not None and value >= threshold


def _display(path: Path) -> str:
    """A path as results record it: relative to the repository, or just its name, never a home directory."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return path.name


def _record(ck: Checkpoint, run_dir: Path) -> dict:
    return {"file": str(ck.path.relative_to(run_dir)), "steps": ck.steps, "mtime": ck.mtime, "final": ck.final,
            "bytes": ck.path.stat().st_size, "sha256": sha256_file(ck.path)}


def _batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def evaluate_run(run_dir: Path, tracks: dict, *, until_crossing: bool = False, workers: int = 1,
                 evaluator: Path = EVALUATOR, metalpuffer: Path = METALPUFFER) -> dict:
    info = json.loads((run_dir / "job.json").read_text())
    job, times = info["job"], recorded_times(info)
    engine = job["engine"]
    cks = (metalpuffer_checkpoints(run_dir, times) if engine == "metalpuffer"
           else pufferlib_checkpoints(run_dir, job["job_id"], times=times))
    threshold = tracks["thresholds"]["primary"][tracks["thresholds"]["tuning_objective"]]
    records = {ck.steps: _record(ck, run_dir) for ck in cks}
    try:
        scored = _evaluate_checkpoints(run_dir, job, cks, records, tracks, threshold, until_crossing, workers,
                                       evaluator, metalpuffer)
    finally:  # conversions are derived files, rebuilt on demand: none outlives the evaluation
        for ck in cks:
            Path(f"{ck.path}.mpw").unlink(missing_ok=True)
    out = {**scored, "time_source": RECORDED if times is not None else FROM_FILE}
    tmp = run_dir / "evals.json.tmp"  # written whole, then renamed: a resume never reads half a file
    tmp.write_text(json.dumps(out, indent=1))
    os.replace(tmp, run_dir / "evals.json")
    return out


def _evaluate_checkpoints(run_dir: Path, job: dict, cks: list[Checkpoint], records: dict, tracks: dict,
                          threshold: float, until_crossing: bool, workers: int, evaluator: Path,
                          metalpuffer: Path) -> dict:
    engine, policy = job["engine"], job.get("policy", {})
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        if engine == "metalpuffer":
            list(pool.map(lambda c: _convert(c, metalpuffer), cks))
        for batch in _batches(cks, max(1, workers) if until_crossing else len(cks) or 1):
            curves = list(pool.map(lambda c: evaluate_one(evaluator, engine, c, policy, tracks["eval"]["curve"]),
                                   batch))
            for ck, curve in zip(batch, curves):
                records[ck.steps]["curve"] = curve
            if until_crossing and any(_reaches(c, threshold) for c in curves):
                break
        final = next((ck for ck in cks if ck.final), None)
        final_eval = None
        if final is not None and not until_crossing:
            final_eval = {"file": records[final.steps]["file"], "steps": final.steps,
                          "result": evaluate_one(evaluator, engine, final, policy, tracks["eval"]["final"])}
    return {"run": job["job_id"], "engine": engine, "mode": "until_crossing" if until_crossing else "all",
            "tuning_threshold": threshold, "protocol": tracks["eval"],
            "evaluator": {"file": _display(evaluator), "sha256": sha256_file(evaluator)},
            "checkpoints": [records[s] for s in sorted(records)], "final_eval": final_eval}


def first_crossing(evals: dict, threshold: float) -> dict | None:
    """The first checkpoint, in step order, whose curve evaluation reaches the threshold."""
    for rec in evals["checkpoints"]:
        if "curve" in rec and _reaches(rec["curve"], threshold):
            return rec
    return None


def prune(run_dir: Path, evals: dict) -> list[str]:
    """Deletes every checkpoint except the final one and the first to reach the tuning threshold, and every .mpw.
    evals.json must already record each checkpoint's hash, size and time."""
    crossing = first_crossing(evals, evals["tuning_threshold"])
    keep = {rec["file"] for rec in evals["checkpoints"] if rec["final"]}
    if crossing is not None:
        keep.add(crossing["file"])
    removed = []
    for rec in evals["checkpoints"]:
        path = run_dir / rec["file"]
        mpw = Path(f"{path}.mpw")
        if mpw.exists():
            mpw.unlink()
        if rec["file"] not in keep and path.exists():
            path.unlink()
            removed.append(rec["file"])
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--until-crossing", action="store_true")
    parser.add_argument("--prune", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--evaluator", type=Path, default=EVALUATOR)
    parser.add_argument("--metalpuffer", type=Path, default=METALPUFFER)
    args = parser.parse_args()
    tracks = jobs.load_tracks()
    for run_dir in args.runs:
        evals = evaluate_run(run_dir, tracks, until_crossing=args.until_crossing, workers=args.workers,
                             evaluator=args.evaluator, metalpuffer=args.metalpuffer)
        removed = prune(run_dir, evals) if args.prune else []
        evaluated = [c for c in evals["checkpoints"] if "curve" in c]
        last = score(evaluated[-1]["curve"]) if evaluated else None
        print(f"{run_dir.name}: {len(evaluated)} of {len(evals['checkpoints'])} checkpoints evaluated, last mean "
              + (f"{last:.2f}" if last is not None else "none (non-finite policy)") if evaluated
              else f"{run_dir.name}: no checkpoints", f"({len(removed)} pruned)" if removed else "")
    for root in sorted({sealed for r in args.runs if (sealed := _sealed_root(r)) is not None}):
        sums.reseal(root)
        print(f"{root}: seal extended to the evaluations")
    return 0


def _sealed_root(run_dir: Path) -> Path | None:
    """The session directory sealing this run: its parent (Metal) or grandparent (CUDA confirmatory), if sealed."""
    return next((d for d in (run_dir.resolve().parent, run_dir.resolve().parent.parent)
                 if (d / sums.SUMS).exists()), None)


if __name__ == "__main__":
    raise SystemExit(main())
