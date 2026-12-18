"""MetalPuffer's per-phase GPU profile (MP_PROFILE_KERNELS=1): the commands that produce it, and reading it.

With the variable set, MetalPuffer gives each phase of an iteration its own timed compute encoder and prints the GPU
time per iteration of each phase, averaged over the iterations after a short warm-up. The engine also prints the
update's shape, so the rates below need no knowledge of its defaults.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from runner import jobs

# The labels MetalPuffer gives its encoders (src/ppo.mm, src/network.mm), grouped by what they do.
GROUPS: Mapping[str, str] = {
    "roll_body": "rollout", "roll_heads": "rollout", "env_step": "rollout", "rollout_net": "rollout",
    "rollout_copy": "rollout", "rollout_opp": "rollout", "rollout_boot": "rollout", "opp_sync": "rollout",
    "gae": "advantages", "adv_stats": "advantages",
    "mb_gather": "gather",
    "fwd_in": "input_layer", "bwd_enc": "input_layer",
    "fwd_gemm": "layer_gemm", "bwd_dx": "layer_gemm", "bwd_dw": "layer_gemm",
    "fwd_scan": "scan", "bwd_scan": "scan",
    "fwd_heads": "heads_and_loss", "bwd_heads": "heads_and_loss", "ppo_loss": "heads_and_loss",
    "grad_norm": "optimizer", "adamw": "optimizer", "obs_rms": "optimizer",
    "flash_ppo": "flash", "flash_reduce": "flash",
}
LAYER_GEMMS = ("fwd_gemm", "bwd_dx", "bwd_dw")

_CONFIG = re.compile(r"^\[profile\] config: (.*)$", re.M)
_HEADER = re.compile(r"^\[profile\] GPU time per iteration over (\d+) iterations \((\d+) encoders/iter", re.M)
_ROW = re.compile(r"^\[profile\]   (\S+)\s+([0-9.]+) ms/iter\s+[0-9.]+%$", re.M)
_SUM = re.compile(r"^\[profile\] sum\s+([0-9.]+) ms/iter \| command buffers\s+([0-9.]+) ms/iter \| coverage\s+([0-9.]+)%",
                  re.M)
_DROPPED = re.compile(r"^\[profile\] dropped: (\d+) bad samples, (\d+) unresolved iterations, (\d+) encoders over "
                      r"capacity", re.M)


def parse(text: str) -> dict:
    """The profile in a run's output: its update shape, each phase's GPU ms per iteration, and the totals."""
    if "[profile] no iterations profiled" in text:
        raise ValueError("no iterations profiled: the run needs more iterations than the profiler's warm-up")
    header, total = _HEADER.search(text), _SUM.search(text)
    if not header or not total:
        raise ValueError("no profile in the output: was MP_PROFILE_KERNELS set?")
    config = _CONFIG.search(text)
    dropped = _DROPPED.search(text)
    return {
        "config": {k: int(v) for k, v in (kv.split("=") for kv in config.group(1).split())} if config else None,
        "iterations": int(header.group(1)),
        "encoders_per_iter": int(header.group(2)),
        "phases": {label: float(ms) for label, ms in _ROW.findall(text)},
        "sum_ms": float(total.group(1)),
        "command_buffer_ms": float(total.group(2)),
        "coverage_pct": float(total.group(3)),
        "dropped": None if not dropped else {"bad_samples": int(dropped.group(1)),
                                             "unresolved_iterations": int(dropped.group(2)),
                                             "encoders_over_capacity": int(dropped.group(3))},
    }


def group(phase_ms: Mapping[str, float]) -> dict[str, float]:
    """GPU ms per iteration of each group of phases. A label this module does not know is counted as other."""
    out: dict[str, float] = {}
    for label, ms in phase_ms.items():
        key = GROUPS.get(label, "other")
        out[key] = out.get(key, 0.0) + ms
    return out


def layer_gemm_tflops(parsed: Mapping) -> dict[str, float]:
    """The rate of each MinGRU layer product: each layer projects H to 3H once per minibatch in the forward pass, and
    its input and weight gradients take as many operations in the backward pass (2 N H 3H each)."""
    c = parsed["config"]
    flop = 2.0 * c["minibatch_samples"] * c["hidden"] * 3 * c["hidden"] * c["layers"] * c["epochs"] * c["minibatches"]
    return {label: flop / (parsed["phases"][label] * 1e-3) / 1e12 for label in LAYER_GEMMS if label in parsed["phases"]}


def _job(tracks: dict, tuned: dict, kind: str) -> jobs.Job:
    seed = tracks["seeds"]["confirmatory"][0]
    found = [j for j in jobs.confirmatory_jobs(tracks, "metalpuffer", tuned) if j.kind == kind and j.seed == seed]
    if len(found) != 1:
        raise ValueError(f"no single confirmatory {kind} job at seed {seed}")
    return found[0]


def confirmatory_command(tracks: dict, tuned: dict, kind: str, binary: str, run_dir: Path) -> list[str]:
    """The command the confirmatory session ran for this arm at its first seed."""
    return jobs.command(tracks, _job(tracks, tuned, kind), binary, run_dir)


def profile_command(tracks: dict, tuned: dict, kind: str, binary: str, run_dir: Path, rollouts: int) -> list[str]:
    """The arm's confirmatory command for `rollouts` rollouts and without checkpoints: everything else is unchanged."""
    if rollouts < 1:
        raise ValueError("a profile needs at least one rollout")
    job = _job(tracks, tuned, kind)
    cmd = jobs.command(tracks, job, binary, run_dir)
    out: list[str] = []
    skip = False
    for i, arg in enumerate(cmd):
        if skip:
            skip = False
            continue
        if arg in ("--save", "--save-every"):
            skip = True
            continue
        out.append(str(rollouts * job.batch) if i > 0 and cmd[i - 1] == "--total-steps" else arg)
    return out
