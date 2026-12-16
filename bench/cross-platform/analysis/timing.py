"""Where each engine's training time goes, and how much optimizer work it does per agent step (BENCHMARK_PLAN.md
section 8: rollout and update time, inference rate, optimizer samples, physics frames).

Everything here covers the steady-state window that Run.steady_sps uses: from the first log point at or after 10% of
the budget (runs.STEADY_FROM) to the last. Two figures cover what lies outside the engine's clock instead, so that cold
start is reported apart from the steady state (section 7):
- startup_s, the cold start: from launch to the zero of the engine's clock (Run.startup_s). It is anchored on the first
  checkpoint, so only runs that write checkpoints have it. MetalPuffer compiles its shader libraries before its
  clock starts and some pipelines on first use within it (METHOD.md, Clocks), and logs no separate compile time.
  PufferLib leaves CUDA graph capture out of its clock, so a capture before the first checkpoint falls in its cold
  start.
- non_training_s: the process's wall time less the engine's clock at its last log point, so setup, compiles before
  the clock, final saves and teardown.

- MetalPuffer logs, each iteration, moving averages of its rollout, GAE, training and synchronisation times
  (train.jsonl: rollout_ms, gae_ms, train_ms, sync_ms; src/ppo.mm, finish_iter_metrics: alpha 0.15, started at the
  first iteration's times). The breakdown averages them over the steady window, so it is measured but smoothed. On
  the confirmatory runs, each iteration's own times, recovered by inverting the averages, give the same update share
  to within 0.03 points; the tuned arm's 13 iterations leave its mean update time 0.7% lower than theirs.
- PufferLib records, for each logging interval of at least 0.6 s, the seconds spent in each profiled phase:
  perf/rollout, with its parts perf/eval_model, perf/eval_env and perf/eval_copy, and perf/train
  (src/pufferl.cu:3170-3180).
  - Its run log keeps these as bin means over at most sweep.downsample bins. When there are fewer intervals than
    bins, it fills the rest with copies of the last one (log_history_bin_mean). So per-rollout times cannot be read
    directly.
  - Shares can be: each phase's share of the profiled time over the window, multiplied by the time per rollout at
    the steady rate. That assumes the time outside the profiled phases is small, so these figures are labelled
    calculated.

The rollout rate is agent steps per second of rollout time. A rollout steps the envs and runs the policy, so it is
not inference alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.runs import STEADY_FROM, Run  # noqa: E402

FRAMES_PER_STEP = 3  # Breakout's frameskip
METAL_DEFAULT_EPOCHS = 2  # MetalPuffer's --epochs default (src/main.mm usage text)
METAL_PHASES = ("rollout_ms", "gae_ms", "train_ms", "sync_ms")
PUFFER_ROLLOUT_PARTS = ("eval_model", "eval_env", "eval_copy")
EMPTY = {"source": None, "rollout_ms": None, "update_ms": None, "rollout_share": None, "rollout_rate": None,
         "rollout_parts": None}


def _window_start(run: Run) -> int | None:
    """Agent steps at the first log point of the steady-state window."""
    return next((s for s, _ in run.log_points if s >= STEADY_FROM * run.budget_steps), None)


def _flag(args: tuple[str, ...], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args[:-1] else None


def replay_factor(run: Run) -> float | None:
    """Samples passed through a gradient step per agent step collected."""
    if run.engine == "metalpuffer":
        epochs = _flag(run.config_args, "--epochs")
        return float(epochs) if epochs is not None else float(METAL_DEFAULT_EPOCHS)
    train = run.resolved.get("train", {})
    if "replay_ratio" not in train or "minibatch_size" not in train:
        return None
    minibatch = int(float(train["minibatch_size"]))
    minibatches = int(float(train["replay_ratio"]) * run.batch / minibatch)  # src/pufferl.cu:1501, a C truncation
    return minibatches * minibatch / run.batch


def _metal(run: Run, start: int) -> dict:
    m = run.engine_metrics
    if not all(k in m for k in ("steps", *METAL_PHASES)):
        return dict(EMPTY)
    rows = [i for i, s in enumerate(m["steps"]) if s > start]
    if not rows:
        return dict(EMPTY)
    mean = {k: sum(m[k][i] for i in rows) / len(rows) for k in METAL_PHASES}
    update = mean["gae_ms"] + mean["train_ms"] + mean["sync_ms"]
    return {"source": "measured", "rollout_ms": mean["rollout_ms"], "update_ms": update,
            "rollout_share": mean["rollout_ms"] / (mean["rollout_ms"] + update),
            "rollout_rate": run.batch / (mean["rollout_ms"] / 1000.0), "rollout_parts": None}


def _puffer(run: Run, start: int, sps: float) -> dict:
    m = run.engine_metrics
    keys = ("agent_steps", "perf/rollout", "perf/train", *(f"perf/{p}" for p in PUFFER_ROLLOUT_PARTS))
    if not all(k in m for k in keys):
        return dict(EMPTY)
    bins, last = [], None
    for i, steps in enumerate(m["agent_steps"]):
        row = tuple(m[k][i] for k in keys)
        if steps > start and row != last:  # a repeated tail bin is a copy, not another interval
            bins.append(dict(zip(keys, row)))
        last = row
    rollout = sum(b["perf/rollout"] for b in bins)
    profiled = rollout + sum(b["perf/train"] for b in bins)
    if not bins or rollout <= 0 or profiled <= 0:
        return dict(EMPTY)
    share = rollout / profiled
    per_rollout_s = run.batch / sps
    return {"source": "calculated", "rollout_ms": 1000.0 * share * per_rollout_s,
            "update_ms": 1000.0 * (1.0 - share) * per_rollout_s, "rollout_share": share,
            "rollout_rate": sps / share,
            "rollout_parts": {p: sum(b[f"perf/{p}"] for b in bins) / rollout for p in PUFFER_ROLLOUT_PARTS}}


def breakdown(run: Run) -> dict:
    """The run's time per rollout, split into rollout and update, and the rates derived from its steady rate."""
    sps, start = run.steady_sps, _window_start(run)
    if sps is None or start is None:
        out = dict(EMPTY)
    else:
        out = _metal(run, start) if run.engine == "metalpuffer" else _puffer(run, start, sps)
    factor = replay_factor(run)
    outside = {"non_training_s": run.non_training_s}
    if run.checkpoints:  # the cold start's anchor; a run without checkpoints has none, rather than a missing one
        outside["startup_s"] = run.startup_s
    return {**out, "replay_factor": factor,
            "physics_frames_per_s": FRAMES_PER_STEP * sps if sps is not None else None,
            "optimizer_samples_per_s": factor * sps if factor is not None and sps is not None else None, **outside}
