#!/usr/bin/env python3
"""One timed launch, on the published clock.

  trial.py SPEC.json OUT_DIR

SPEC: {"tree": engine checkout, "seed": int, "flags": {flag: value}, "env": {name: value},
       "scorer": path to the CPU scorer}

The clock, the trainer invocation and the scoring are the repository's own
bench/learning/run_one.py and bench/verification/run.py, imported from this
checkout. This file changes only which engine is launched and the declared
overrides. Every file the trainer and scorer write is kept in OUT_DIR.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
BATCH = 512 * 32  # run_one.py checks every logged rollout against this batch

# Training hyperparameters an experiment may set. Anything else, such as the
# environment, seed, rewards, a checkpoint to load or an output path, is refused.
FLAGS = {"--total-steps", "--num-envs", "--bptt", "--minibatches", "--epochs", "--muon-lr", "--lr", "--muon-momentum",
         "--muon-input-gains", "--min-lr-ratio", "--lr-total-steps", "--gamma", "--gae-lambda", "--clip-coef",
         "--vf-coef", "--ent-coef", "--max-grad-norm", "--vf-clip-coef"}
ENV = {"MP_CPU_SHARE", "MP_CPU_THREADS", "MP_ROLLOUT_PATH", "MP_FLASH_FWD_HEADS", "MP_BWD_512"}


def override(args: list[str], runtime: dict, flags: dict, env: dict) -> tuple[list[str], dict, int]:
    """The frontier command with declared overrides. An env value of null unsets the variable."""
    if bad := sorted(set(flags) - FLAGS) + sorted(set(env) - ENV):
        raise ValueError(f"not a permitted override: {', '.join(bad)}")
    args = list(args)
    for k, v in flags.items():
        if k in args:
            args[args.index(k) + 1] = str(v)
        else:
            args += [k, str(v)]
    runtime = {k: str(v) for k, v in {**runtime, **env}.items() if v is not None}

    def value(flag):
        return int(args[args.index(flag) + 1])

    if value("--num-envs") * value("--bptt") != BATCH:
        raise ValueError(f"the published runner needs {BATCH} decisions per rollout")
    if value("--total-steps") % BATCH:
        raise ValueError("--total-steps must be a whole number of rollouts")
    return args, runtime, value("--total-steps")


def main(spec: dict, out: Path) -> None:
    # Imported here so that override() can be tested without the scorer.
    sys.path[:0] = [str(BENCH / "verification"), str(BENCH / "learning"), str(BENCH / "head_to_head")]
    import run as verification
    import run_one

    base = run_one.command

    def command(name, seed, folder):
        args, runtime, _ = base(name, seed, folder)
        args, runtime, steps = override(args, runtime, spec.get("flags", {}), spec.get("env", {}))
        run_one.ROLLOUTS[name] = steps // BATCH
        return args, runtime, steps

    # ROOT selects the engine, its shaders and its copy of the environment file.
    # campaign.py has checked that copy against the locked hash.
    run_one.command, run_one.ROOT = command, Path(spec["tree"]).resolve()
    with verification.using(Path(spec["scorer"])):
        run_one.run(spec["seed"], out, name="gpu-short")


if __name__ == "__main__":
    main(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
