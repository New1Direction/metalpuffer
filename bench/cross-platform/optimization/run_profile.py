"""Profile MetalPuffer's GPU time by phase on each confirmatory arm's exact configuration (MP_PROFILE_KERNELS=1).

Run from the repository root, on an otherwise idle Mac:
    python3 bench/cross-platform/optimization/run_profile.py --out bench/cross-platform/results/profile/<name>
    python3 bench/cross-platform/optimization/run_profile.py --out ... --env MP_MPS_GEMM=1   # an engine option

Each arm runs its first confirmatory seed's command with a shorter budget and no checkpoints. The profile splits every
phase into its own timed encoder, which adds a little GPU time, so its numbers attribute time: they are not throughput
records. Writes <arm>.log (the run's output), <arm>.json (the parsed profile with its provenance) and summary.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimization import phases  # noqa: E402
from runner import jobs  # noqa: E402

ARMS = ("track_a", "defaults", "tuned")
DEFAULT_ROLLOUTS = {"track_a": 50, "defaults": 50, "tuned": 6}  # each past the profiler's 3 warm-up iterations
TUNED_PATH = Path(__file__).resolve().parents[1] / "configs" / "tuned_metalpuffer.json"
RUNS_DIR = Path("bench/cross-platform/build/profile_runs")
RUN_TIMEOUT_S = 1800


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extra_env(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key.startswith("MP_"):
            raise SystemExit(f"--env takes MP_NAME=VALUE, not {pair!r}")
        out[key] = value
    return out


def profile_arm(arm: str, binary: str, out: Path, extra: dict[str, str], rollouts: int, tuned: dict) -> dict:
    run_dir = RUNS_DIR / out.name / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = phases.profile_command(jobs.load_tracks(), tuned, arm, binary, run_dir, rollouts)
    env = {**os.environ, "MP_PROFILE_KERNELS": "1", **extra}
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
    (out / f"{arm}.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        raise SystemExit(f"{arm}: exit {done.returncode}; see {out / f'{arm}.log'}")
    parsed = phases.parse(done.stdout)
    record = {"arm": arm, "command": cmd, "env": {"MP_PROFILE_KERNELS": "1", **extra}, "rollouts": rollouts,
              "binary_sha256": _sha256(Path(binary)), "git_commit": _git("rev-parse", "HEAD"),
              "git_dirty_paths": len(_git("status", "--porcelain").splitlines()), "profile": parsed,
              "groups_ms": phases.group(parsed["phases"]), "layer_gemm_tflops": phases.layer_gemm_tflops(parsed)}
    (out / f"{arm}.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def summary(records: list[dict]) -> str:
    lines = ["# GPU time by phase", "",
             "GPU ms per iteration of each group of phases (measured; the shares are calculated), and the rate of the "
             "MinGRU layer products (calculated from their measured times and the shapes the engine printed).", "",
             "| Group | " + " | ".join(r["arm"] for r in records) + " |", "|---|" + "---|" * len(records)]
    groups = sorted({g for r in records for g in r["groups_ms"]}, key=lambda g: -max(r["groups_ms"].get(g, 0) for r in records))
    for g in groups:
        cells = [f"{r['groups_ms'].get(g, 0.0):.2f} ({100 * r['groups_ms'].get(g, 0.0) / r['profile']['sum_ms']:.1f}%)"
                 for r in records]
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    lines.append("| sum of phases | " + " | ".join(f"{r['profile']['sum_ms']:.2f}" for r in records) + " |")
    lines.append("| command buffers | " + " | ".join(f"{r['profile']['command_buffer_ms']:.2f}" for r in records) + " |")
    for label in phases.LAYER_GEMMS:
        lines.append(f"| {label} TFLOPS | " + " | ".join(f"{r['layer_gemm_tflops'].get(label, float('nan')):.2f}"
                                                        for r in records) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Profile MetalPuffer's GPU time by phase on each confirmatory arm.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--binary", default="./metalpuffer")
    ap.add_argument("--env", action="append", default=[], help="an engine option MP_NAME=VALUE (repeatable)")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = ap.parse_args()
    if not Path("examples/puffer_breakout.metal").is_file():
        raise SystemExit("run from the repository root")
    args.out.mkdir(parents=True, exist_ok=True)
    tuned = json.loads(TUNED_PATH.read_text())
    extra = _extra_env(args.env)
    records = [profile_arm(arm, args.binary, args.out, extra, DEFAULT_ROLLOUTS[arm], tuned) for arm in args.arms]
    (args.out / "summary.md").write_text(summary(records))
    print((args.out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
