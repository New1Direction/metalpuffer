"""Interleaved speed comparison of MetalPuffer's default fp16 path and one engine option (optimization/PLAN.md).

Run from the repository root, on an otherwise idle Mac, with the engine built:
    python3 bench/cross-platform/optimization/speed_compare.py --option MP_MPS_GEMM=1 --out <dir> [--reps 4]
Each configuration is a confirmatory arm's command, checkpoint saves included, with a shorter budget (and, for the
exploratory one, the flags it names). For each repeat and configuration, the default run and the option's run go one
after the other, with the benchmark's 2 s gap. The order is balanced: even repeats reverse the configurations and run
the option first. Each run's training log and output are kept in <dir>/<config>-<default|option>-r<rep>/; its
checkpoints stay under build/speed_runs/. <dir>/summary.json and summary.md give each run's steady-state rate, as the
benchmark defines it (analysis/runs.py, steady_rate). The engine's logged update time is a moving average that keeps
part of the first iteration's, so it is not reported. A rate alone does not justify an option: the summary also says
whether every run logged the same training results, bit for bit. If not, learning_compare.py has to pass first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import steady_rate  # noqa: E402
from optimization import phases  # noqa: E402
from optimization.run_profile import TUNED_PATH, _extra_env, _git, _sha256  # noqa: E402
from runner import jobs  # noqa: E402
from runner.session import GAP_S  # noqa: E402

RUN_TIMEOUT_S = 1800
RUNS_DIR = Path("bench/cross-platform/build/speed_runs")
KEPT = ("train.jsonl", "stdout.log")
# Equal in every run of one build at one seed. The episode averages are not: they depend on the order games finish in.
LEARNED = ("steps", "pg_loss", "vf_loss", "entropy", "kl", "clipfrac", "grad_norm", "lr")
# name: (arm whose first-seed confirmatory command it runs, rollouts, flags whose values change)
CONFIGS: dict[str, tuple[str, int, dict[str, str]]] = {
    "tuned": ("tuned", 6, {}),
    "defaults": ("defaults", 50, {}),
    "track_a": ("track_a", 419, {}),
    # exploratory: Track A's workload at hidden 128 with 32,768-sample minibatches, within MPS's fast range
    "track_a_h128_mb4": ("track_a", 100, {"--hidden": "128", "--minibatches": "4"}),
}


def with_values(cmd: list[str], values: dict[str, str]) -> list[str]:
    """cmd with the value after each named flag replaced; every flag must be present."""
    missing = [flag for flag in values if flag not in cmd]
    if missing:
        raise ValueError(f"the command has no {', '.join(missing)}")
    return [values[cmd[i - 1]] if i > 0 and cmd[i - 1] in values else arg for i, arg in enumerate(cmd)]


def config_command(name: str, tracks: dict, tuned: dict, binary: str, run_dir: Path) -> list[str]:
    """The arm's confirmatory command for its first seed, with `rollouts` iterations' budget and the named flags."""
    arm, rollouts, values = CONFIGS[name]
    budget = str(rollouts * phases._job(tracks, tuned, arm).batch)
    return with_values(phases.confirmatory_command(tracks, tuned, arm, binary, run_dir),
                       {"--total-steps": budget, **values})


def run_order(configs: Sequence[str], reps: int) -> list[tuple[int, str, str]]:
    """(repeat, configuration, mode) in the order they run. Odd repeats take the configurations in order with the
    default first; even repeats reverse the configurations and run the option first. Over an even number of repeats,
    each mode runs first equally often, and the order's drift falls on both modes alike."""
    if reps < 2 or reps % 2:
        raise ValueError(f"the order balances only over an even number of repeats, not {reps}")
    out = []
    for rep in range(1, reps + 1):
        names = list(configs) if rep % 2 else list(reversed(configs))
        modes = ("default", "option") if rep % 2 else ("option", "default")
        out += [(rep, name, mode) for name in names for mode in modes]
    return out


def keep_logs(run_dir: Path, dest: Path) -> None:
    """Copies a run's training log and output to dest. Its checkpoints stay where the run wrote them."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in KEPT:
        shutil.copyfile(run_dir / name, dest / name)


def results_sha256(rows: list[dict]) -> str:
    """A checksum of what the learner computed in every iteration. The engine logs these floats exactly."""
    return hashlib.sha256(json.dumps([[r[k] for k in LEARNED] for r in rows]).encode()).hexdigest()


def run_stats(rows: list[dict]) -> dict:
    """The steady-state rate of one run's log, over the benchmark's steady-state window, and its results' checksum."""
    if not rows:
        raise ValueError("the run logged nothing")
    budget = int(rows[-1]["steps"])
    points = [(int(r["steps"]), float(r["elapsed_s"])) for r in rows]
    return {"steps": budget, "steady_sps": steady_rate(points, budget), "results_sha256": results_sha256(rows)}


def compare(runs: list[dict]) -> dict:
    """Per configuration: each mode's rates, the option's median rate over the default's, and whether every run of both
    modes logged identical results."""
    out: dict[str, dict] = {}
    for name in dict.fromkeys(r["config"] for r in runs):
        rates = {mode: [r["steady_sps"] for r in runs if r["config"] == name and r["mode"] == mode]
                 for mode in ("default", "option")}
        out[name] = {"steady_sps": rates,
                     "ratio_of_medians": statistics.median(rates["option"]) / statistics.median(rates["default"]),
                     "same_results": len({r["results_sha256"] for r in runs if r["config"] == name}) == 1}
    return out


def summary_md(option: dict[str, str], result: dict) -> str:
    lines = [f"Option: {' '.join(f'{k}={v}' for k, v in option.items())}. Steady-state agent steps/s (measured) and "
             "the option's median over the default's median (calculated).", "",
             "| Configuration | Default: median (runs) | Option: median (runs) | Ratio | Same training results |",
             "|---|---|---|---|---|"]
    for name, r in result.items():
        d, o = r["steady_sps"]["default"], r["steady_sps"]["option"]
        lines.append(f"| {name} | {statistics.median(d) / 1e6:.4f}M ({', '.join(f'{x / 1e6:.4f}' for x in d)}) | "
                     f"{statistics.median(o) / 1e6:.4f}M ({', '.join(f'{x / 1e6:.4f}' for x in o)}) | "
                     f"{r['ratio_of_medians']:.3f} | {'yes' if r['same_results'] else 'NO: speed only'} |")
    return "\n".join(lines) + "\n"


def run_one(cmd: list[str], env: dict[str, str], run_dir: Path) -> list[dict]:
    with (run_dir / "stdout.log").open("w") as log:
        done = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=RUN_TIMEOUT_S)
    if done.returncode != 0:
        raise SystemExit(f"exit {done.returncode}: see {run_dir / 'stdout.log'}")
    return [json.loads(line) for line in (run_dir / "train.jsonl").read_text().splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Interleaved speed comparison of the default path and one engine option.")
    ap.add_argument("--option", action="append", required=True, help="the engine option, MP_NAME=VALUE")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--binary", default="./metalpuffer")
    args = ap.parse_args()
    if not Path("examples/puffer_breakout.metal").is_file():
        raise SystemExit("run from the repository root")
    option = _extra_env(args.option)
    tracks, tuned = jobs.load_tracks(), json.loads(TUNED_PATH.read_text())
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    order = run_order(args.configs, args.reps)
    runs_root = RUNS_DIR / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{args.out.name}"
    runs, commands = [], {}
    for rep, name, mode in order:
        env = {**base_env, **option} if mode == "option" else base_env
        label = f"{name}-{mode}-r{rep}"
        run_dir = runs_root / label
        run_dir.mkdir(parents=True)
        cmd = config_command(name, tracks, tuned, args.binary, run_dir)
        commands[name] = config_command(name, tracks, tuned, args.binary, Path("<run_dir>"))
        rows = run_one(cmd, env, run_dir)
        keep_logs(run_dir, args.out / label)
        runs.append({"config": name, "mode": mode, "rep": rep, **run_stats(rows)})
        print(f"{label}: {runs[-1]['steady_sps'] / 1e6:.4f}M steps/s", flush=True)
        time.sleep(GAP_S)
    result = compare(runs)
    record = {"option": option, "reps": args.reps, "order": order, "runs_dir": str(runs_root), "commands": commands,
              "binary_sha256": _sha256(Path(args.binary)), "git_commit": _git("rev-parse", "HEAD"),
              "git_dirty_paths": len(_git("status", "--porcelain").splitlines()), "runs": runs, "result": result}
    (args.out / "summary.json").write_text(json.dumps(record, indent=1) + "\n")
    (args.out / "summary.md").write_text(summary_md(option, result))
    print((args.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
