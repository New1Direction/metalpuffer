"""The runs each phase of the benchmark executes, and the exact command for each (BENCHMARK_PLAN.md, configs/).

A job is one training process. Its command is built here and nowhere else, so the plan, the runners and the
analysis agree on budgets, checkpoint spacing, seeds and order.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from . import search

TRACKS_PATH = Path(__file__).resolve().parents[1] / "configs" / "tracks.json"
CONFIRMATORY_KINDS = ("track_a", "defaults", "tuned")
NO_PERIODIC_CHECKPOINTS = 1_000_000_000  # PufferLib still saves its final checkpoint
METAL_HIDDEN_FLAG = "--hidden"  # each engine's hidden-size setting, as configs/search_space.json maps it
PUFFERLIB_HIDDEN_KEY = "policy.hidden_size"
PUFFERLIB_FLAGS = ("--headless",)  # arguments puffer takes that are not ini overrides


@dataclass(frozen=True)
class Job:
    job_id: str
    kind: str  # trial | track_a | defaults | tuned | sustained | size
    engine: str
    seed: int
    config_args: tuple[str, ...]
    batch: int  # agent steps per rollout
    checkpoints: bool
    wall_limit_s: float
    policy: dict = field(default_factory=dict, compare=False)  # what the evaluator needs (PufferLib dims)


def load_tracks(path: Path = TRACKS_PATH) -> dict:
    with path.open() as f:
        return json.load(f)


def budget_steps(tracks: dict, batch: int) -> int:
    """The largest whole number of rollouts that fits in the step budget."""
    rollouts = tracks["budget_steps"] // batch
    if rollouts < 1:
        raise ValueError(f"a rollout of {batch} steps does not fit in the budget of {tracks['budget_steps']}")
    return rollouts * batch


def checkpoint_every(tracks: dict, batch: int) -> int:
    """Rollouts between checkpoints: the fewest that cover checkpoint_every_steps."""
    return max(1, math.ceil(tracks["checkpoint_every_steps"] / batch))


def _order_key(seed: int, job_id: str) -> str:
    return hashlib.sha256(f"{seed}:{job_id}".encode()).hexdigest()


def shuffled(jobs: list[Job], seed: int) -> list[Job]:
    """A reproducible order that depends only on the seed and the job ids, not on any library's generator."""
    return sorted(jobs, key=lambda j: _order_key(seed, j.job_id))


def _seed_range(tracks: dict, name: str) -> range:
    lo, hi = tracks["seeds"][name]
    return range(lo, hi + 1)


def _pufferlib_policy(entry: dict) -> dict:
    return {"hidden_size": entry["hidden_size"], "num_layers": entry["num_layers"]}


def tuning_jobs(tracks: dict, space: dict, engine: str) -> list[Job]:
    out = []
    for trial in _seed_range(tracks, "trials"):
        params = search.sample_trial(space, engine, trial)
        policy = _pufferlib_policy(params) if engine == "pufferlib" else {}
        out.append(Job(job_id=f"trial-{trial:02d}", kind="trial", engine=engine, seed=trial,
                       config_args=tuple(search.engine_args(space, engine, params)),
                       batch=int(params["total_agents"]) * int(params["horizon"]), checkpoints=True,
                       wall_limit_s=float(space["trial_wall_limit_s"]), policy=policy))
    return shuffled(out, tracks["order_seed"])


def _arm_job(tracks: dict, engine: str, kind: str, seed: int, entry: dict) -> Job:
    policy = _pufferlib_policy(entry) if engine == "pufferlib" else {}
    return Job(job_id=f"{kind}-s{seed}", kind=kind, engine=engine, seed=seed, config_args=tuple(entry["args"]),
               batch=entry["total_agents"] * entry["horizon"], checkpoints=kind in ("defaults", "tuned"),
               wall_limit_s=float(tracks["run_wall_limit_s"]), policy=policy)


def confirmatory_jobs(tracks: dict, engine: str, tuned: dict | None, include_tuned: bool = True) -> list[Job]:
    """Track A, defaults and tuned runs in one shuffled order, then the sustained block back to back."""
    if include_tuned and tuned is None:
        raise ValueError("the tuned arm needs Track B's selected configuration")
    if include_tuned and tuned is not None and tuned.get("engine") != engine:
        raise ValueError(f"the tuned configuration is for {tuned.get('engine')}, not {engine}")
    arms = {"track_a": tracks[engine]["track_a"], "defaults": tracks[engine]["defaults"]}
    if include_tuned and tuned is not None:
        arms["tuned"] = tuned
    main = [_arm_job(tracks, engine, kind, seed, entry)
            for kind, entry in arms.items() for seed in _seed_range(tracks, "confirmatory")]
    sustained = [_arm_job(tracks, engine, "sustained", seed, tracks[engine]["track_a"])
                 for seed in _seed_range(tracks, "sustained")]
    return shuffled(main, tracks["order_seed"]) + sustained


def hidden_size(args: Sequence[str]) -> int | None:
    """The hidden size an engine's arguments set: MetalPuffer's --hidden H or PufferLib's --policy.hidden_size=H."""
    args = list(args)
    if METAL_HIDDEN_FLAG in args:
        return int(args[args.index(METAL_HIDDEN_FLAG) + 1])
    prefix = f"--{PUFFERLIB_HIDDEN_KEY}="
    return next((int(a[len(prefix):]) for a in args if a.startswith(prefix)), None)


def _sized(tracks: dict, engine: str, hidden: int) -> tuple[str, ...]:
    args = list(tracks[engine]["track_a"]["args"])
    if engine == "pufferlib":
        return (*args, f"--{PUFFERLIB_HIDDEN_KEY}={hidden}")
    at = args.index(METAL_HIDDEN_FLAG) + 1
    return (*args[:at], str(hidden), *args[at + 1:])


def sizes_jobs(tracks: dict, engine: str) -> list[Job]:
    """Amendment 4's exploratory block: Track A at each hidden size, with nothing else changed, in one shuffled
    order. No checkpoints: it measures throughput only."""
    entry = tracks[engine]["track_a"]
    out = []
    for hidden in tracks["sizes"]["hidden"]:
        policy = _pufferlib_policy({**entry, "hidden_size": hidden}) if engine == "pufferlib" else {}
        out += [Job(job_id=f"size-h{hidden:04d}-s{seed}", kind="size", engine=engine, seed=seed,
                    config_args=_sized(tracks, engine, hidden), batch=entry["total_agents"] * entry["horizon"],
                    checkpoints=False, wall_limit_s=float(tracks["run_wall_limit_s"]), policy=policy)
                for seed in _seed_range(tracks, "sizes")]
    return shuffled(out, tracks["order_seed"])


def command(tracks: dict, job: Job, binary: str, run_dir: Path) -> list[str]:
    every = checkpoint_every(tracks, job.batch)
    if job.engine == "metalpuffer":
        mp = tracks["metalpuffer"]
        cmd = [binary, *mp["env"], *mp["common"], *job.config_args,
               "--total-steps", str(budget_steps(tracks, job.batch)), "--seed", str(job.seed),
               "--log", str(run_dir / "train.jsonl")]
        if job.checkpoints:
            cmd += ["--save", str(run_dir / "ck"), "--save-every", str(every)]
        return cmd
    pl = tracks["pufferlib"]
    interval = every if job.checkpoints else NO_PERIODIC_CHECKPOINTS
    return [binary, *pl["command"], *pl["common"], *job.config_args,
            f"--train.total_timesteps={tracks['budget_steps']}", f"--base.seed={job.seed}",
            f"--base.run_id={job.job_id}", f"--base.checkpoint_dir={run_dir / 'checkpoints'}",
            f"--base.log_dir={run_dir / 'logs'}", f"--base.checkpoint_interval={interval}"]


def declared_keys(ini_dir: Path, env: str = "breakout") -> set[str]:
    """Every section.key that default.ini and the env's ini declare, as PufferLib's loader reads them."""
    keys: set[str] = set()
    for name in ("default.ini", f"{env}.ini"):
        section = None
        for raw in (ini_dir / name).read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip()
            elif "=" in line and section is not None:
                keys.add(f"{section}.{line.split('=', 1)[0].strip()}")
    return keys


def check_pufferlib_overrides(cmd: list[str], ini_dir: Path) -> None:
    """PufferLib stores unknown keys silently, so a misspelled override would change nothing. Refuse it here."""
    keys = declared_keys(ini_dir)
    for arg in cmd[2:]:
        if arg in PUFFERLIB_FLAGS:
            continue
        if not arg.startswith("--") or "=" not in arg:
            raise ValueError(f"not a --section.key=value override: {arg!r}")
        key = arg[2:].split("=", 1)[0].replace("-", "_")
        if key not in keys:
            raise ValueError(f"PufferLib declares no key {key!r} in default.ini or breakout.ini")
