"""Interleaved speed comparison of MetalPuffer's default fp16 path and one engine option (optimization/PLAN.md).

Run from the repository root, on an otherwise idle Mac, with the engine built:
    python3 bench/cross-platform/optimization/speed_compare.py --option MP_MPS_GEMM=1 --out <dir> [--reps 3]
For each repeat and configuration, the default run and the option's run go one after the other, with the benchmark's
2 s gap. Each run's training log and output are kept in <dir>/<config>-<default|option>-r<rep>/. <dir>/summary.json
and summary.md give each run's steady-state rate, as the benchmark defines it (analysis/runs.py, steady_rate), and its
median update time over the same window.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import STEADY_FROM, steady_rate  # noqa: E402
from optimization import phases  # noqa: E402
from optimization.run_profile import TUNED_PATH, _extra_env, _git, _sha256  # noqa: E402
from runner import jobs  # noqa: E402
from runner.session import GAP_S  # noqa: E402

RUN_TIMEOUT_S = 1800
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
    arm, rollouts, values = CONFIGS[name]
    return with_values(phases.profile_command(tracks, tuned, arm, binary, run_dir, rollouts), values)


def run_stats(rows: list[dict]) -> dict:
    """Steady-state rate and median update time of one run's log, over the benchmark's steady-state window."""
    if not rows:
        raise ValueError("the run logged nothing")
    budget = int(rows[-1]["steps"])
    window = [r for r in rows if r["steps"] >= STEADY_FROM * budget]
    return {"steps": budget,
            "steady_sps": steady_rate([(int(r["steps"]), float(r["elapsed_s"])) for r in rows], budget),
            "update_ms": statistics.median(float(r["train_ms"]) for r in window)}


def compare(runs: list[dict]) -> dict:
    """Per configuration: each mode's rates and update times, and the option's median rate over the default's."""
    out: dict[str, dict] = {}
    for name in dict.fromkeys(r["config"] for r in runs):
        mine = {mode: [r for r in runs if r["config"] == name and r["mode"] == mode] for mode in ("default", "option")}
        rates = {mode: [r["steady_sps"] for r in rs] for mode, rs in mine.items()}
        out[name] = {"steady_sps": rates,
                     "update_ms": {mode: [r["update_ms"] for r in rs] for mode, rs in mine.items()},
                     "ratio_of_medians": statistics.median(rates["option"]) / statistics.median(rates["default"])}
    return out


def summary_md(option: dict[str, str], result: dict) -> str:
    lines = [f"Option: {' '.join(f'{k}={v}' for k, v in option.items())}. Steady-state agent steps/s (measured) and "
             "the option's median over the default's median (calculated).", "",
             "| Configuration | Default: median (runs) | Option: median (runs) | Ratio | Update ms, default → option |",
             "|---|---|---|---|---|"]
    for name, r in result.items():
        d, o = r["steady_sps"]["default"], r["steady_sps"]["option"]
        ud, uo = statistics.median(r["update_ms"]["default"]), statistics.median(r["update_ms"]["option"])
        lines.append(f"| {name} | {statistics.median(d) / 1e6:.4f}M ({', '.join(f'{x / 1e6:.4f}' for x in d)}) | "
                     f"{statistics.median(o) / 1e6:.4f}M ({', '.join(f'{x / 1e6:.4f}' for x in o)}) | "
                     f"{r['ratio_of_medians']:.3f} | {ud:.2f} → {uo:.2f} |")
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
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--binary", default="./metalpuffer")
    args = ap.parse_args()
    if not Path("examples/puffer_breakout.metal").is_file():
        raise SystemExit("run from the repository root")
    option = _extra_env(args.option)
    tracks, tuned = jobs.load_tracks(), json.loads(TUNED_PATH.read_text())
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    runs, commands = [], {}
    for rep in range(1, args.reps + 1):
        for name in args.configs:
            for mode, env in (("default", base_env), ("option", {**base_env, **option})):
                run_dir = args.out / f"{name}-{mode}-r{rep}"
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = config_command(name, tracks, tuned, args.binary, run_dir)
                commands[name] = config_command(name, tracks, tuned, args.binary, Path("<run_dir>"))
                runs.append({"config": name, "mode": mode, "rep": rep, **run_stats(run_one(cmd, env, run_dir))})
                print(f"{name} {mode} r{rep}: {runs[-1]['steady_sps'] / 1e6:.4f}M steps/s", flush=True)
                time.sleep(GAP_S)
    result = compare(runs)
    record = {"option": option, "reps": args.reps, "commands": commands, "binary_sha256": _sha256(Path(args.binary)),
              "git_commit": _git("rev-parse", "HEAD"), "git_dirty_paths": len(_git("status", "--porcelain").splitlines()),
              "runs": runs, "result": result}
    (args.out / "summary.json").write_text(json.dumps(record, indent=1) + "\n")
    (args.out / "summary.md").write_text(summary_md(option, result))
    print((args.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
