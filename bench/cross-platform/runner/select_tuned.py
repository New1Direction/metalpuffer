"""Track B selection: ranks a tuning session's trials by the plan's objective and writes configs/tuned_<engine>.json.

Objective (BENCHMARK_PLAN.md, Track B):
  1. time from launch to the first checkpoint whose curve evaluation reaches the tuning threshold, fastest first;
  2. trials that never reach it rank below all that do, by the mean score of their final checkpoint, highest first;
     a trial with no evaluated checkpoint ranks last;
  3. remaining ties go to the lower trial number.
On CUDA, only trials whose network is within amendment 10's limit are ranked (within_limits).

Usage: python3 bench/cross-platform/runner/select_tuned.py SESSION_DIR ENGINE [--write]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
sys.path.insert(0, str(XP))

from runner import evaluate, jobs, search  # noqa: E402

TRIALS_EXPECTED = 24
TUNED_MAX_UNITS = 131_072  # amendment 10: hidden_size squared times num_layers, at most hidden 128 x 8 or 256 x 2


def within_limits(policy: dict) -> bool:
    """Amendment 10: whether a PufferLib network is small enough for the GPU box to measure its tuned arm (its
    checkpoints within the copy-back, its native play within about 3 h at the evaluator's measured speed)."""
    return policy["hidden_size"] ** 2 * policy["num_layers"] <= TUNED_MAX_UNITS


def trial_result(run_dir: Path, threshold: float) -> dict:
    info = json.loads((run_dir / "job.json").read_text())
    job, record = info["job"], info["record"]
    evals_path = run_dir / "evals.json"
    evals = json.loads(evals_path.read_text()) if evals_path.exists() else {"checkpoints": []}
    crossing = evaluate.first_crossing(evals, threshold)
    final = next((c for c in reversed(evals["checkpoints"]) if c["final"]), None)
    final_score = evaluate.score(final["curve"]) if final is not None and "curve" in final else None
    return {"trial": job["seed"], "job_id": job["job_id"], "config_args": job["config_args"], "batch": job["batch"],
            "policy": job.get("policy"),
            "time_to_threshold_s": crossing["mtime"] - record["launch_wall"] if crossing else None,
            "steps_to_threshold": crossing["steps"] if crossing else None,
            "final_score": final_score, "returncode": record["returncode"],
            "killed_reason": record["killed_reason"], "wall_s": record["wall_s"]}


def rank_key(result: dict) -> tuple:
    if result["time_to_threshold_s"] is not None:
        return (0, result["time_to_threshold_s"], result["trial"])
    score = result["final_score"] if result["final_score"] is not None else -math.inf
    return (1, -score, result["trial"])


def rank(results: list[dict]) -> list[dict]:
    return sorted(results, key=rank_key)


def tuned_config(engine: str, best: dict, space: dict) -> dict:
    params = search.sample_trial(space, engine, best["trial"])
    config = {"engine": engine, "trial": best["trial"], "args": list(best["config_args"]), "params": params,
              "total_agents": params["total_agents"], "horizon": params["horizon"]}
    if engine == "pufferlib":
        config["hidden_size"] = params["hidden_size"]
        config["num_layers"] = params["num_layers"]
    return config


def select(session_dir: Path, engine: str, tracks: dict, space: dict) -> dict:
    threshold = tracks["thresholds"]["primary"][tracks["thresholds"]["tuning_objective"]]
    trial_dirs = sorted(session_dir.glob("trial-*"))
    if len(trial_dirs) != TRIALS_EXPECTED or not all((d / "job.json").exists() for d in trial_dirs):
        raise ValueError(f"{session_dir}: expected {TRIALS_EXPECTED} finished trials, found {len(trial_dirs)}")
    results = [trial_result(d, threshold) for d in trial_dirs]
    excluded = []
    if engine == "pufferlib":  # amendment 10: a network the GPU box cannot measure is never the tuned one
        excluded = sorted(r["trial"] for r in results if not within_limits(r["policy"]))
        results = [r for r in results if within_limits(r["policy"])]
    ranked = rank(results)
    out = tuned_config(engine, ranked[0], space)
    out.update({"session": session_dir.name, "threshold": threshold, "ranking": ranked})
    if engine == "pufferlib":
        out["excluded_over_limit"] = excluded
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("engine", choices=search.ENGINES)
    parser.add_argument("--write", action="store_true", help="write configs/tuned_<engine>.json")
    args = parser.parse_args()
    chosen = select(args.session, args.engine, jobs.load_tracks(), search.load_space())
    for r in chosen["ranking"]:
        t = f"{r['time_to_threshold_s']:.1f}s" if r["time_to_threshold_s"] is not None else "never"
        f = f"{r['final_score']:.1f}" if r["final_score"] is not None else "-"
        print(f"trial {r['trial']:2d}: threshold {t:>7s}  final {f:>6s}  rc {r['returncode']}  "
              f"{r['killed_reason'] or ''}")
    print(f"selected trial {chosen['trial']}")
    if args.write:
        path = XP / "configs" / f"tuned_{args.engine}.json"
        path.write_text(json.dumps(chosen, indent=1) + "\n")
        print(f"wrote {path.relative_to(XP)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
