#!/usr/bin/env python3
"""Train a fresh policy with the installed repo binary. Keep all logs and weights."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "head_to_head"))
import evaluate
from common import ROOT, dump, require, sha
from queue_eval import select

# Frozen configurations from the M4 study. No archived files are read here.
BASE_GAINS = "4x8,2x128,4x1,108x0.25"
SHORT_GAINS = "1x16,1x1,1x16,1x4,1x192,1x96,4x1,108x0.25"
ROLLOUTS = {"gpu-short": 172, "gpu": 213, "gpu-long": 320, "hybrid": 213}


def command(name, seed, folder):
    steps = 512 * 32 * ROLLOUTS[name]
    gains = SHORT_GAINS if name == "gpu-short" else BASE_GAINS
    args = [str(ROOT / "metalpuffer"), "--env-metal", str(ROOT / "examples/puffer_breakout.metal")]
    args += "--arch mingru --num-envs 512 --bptt 32 --layers 1 --hidden 32 --epochs 1 --minibatches 4".split()
    args += [
        "--total-steps",
        str(steps),
        "--seed",
        str(seed),
        "--no-tui",
        "--log",
        str(folder / "train.jsonl"),
        "--save",
        str(folder / "ck"),
    ]
    args += (
        "--clamp-rewards --gae-recompute --no-adv-norm --opt muon --lr-schedule cosine "
        "--muon-momentum 0.869982362 --muon-lr 0.0627130643 --lr 0.1 --fp16 "
        "--gamma 0.96761483 --gae-lambda 0.982877254 --clip-coef 0.81228894 --vf-coef 0.5 "
        "--ent-coef 0.00489364704 --max-grad-norm 1.10759413 --vf-clip-coef 4.97819614 --m4-maxout"
    ).split()
    args += ["--muon-input-gains", gains, "--export-infer", str(folder / "net.mpw")]
    runtime = {} if name == "hybrid" else {"MP_CPU_SHARE": "0", "MP_ROLLOUT_PATH": "mega"}
    return args, runtime, steps


def run(seed, folder, *, original=False, name="gpu-short"):
    require(0 <= seed < 2**63 - 7_000_000, "seed out of range")
    folder = folder.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    args, runtime, steps = command(name, seed, folder)
    eval_seed = seed + 7_000_000
    select(4 if original else 10, not original)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "H2H_", "STUDY_"))}
    env.update(runtime, MP_NO_PSO_CACHE="1")
    dump(
        folder / "command.json",
        dict(
            argv=args,
            cwd=str(ROOT),
            MP_NO_PSO_CACHE=1,
            workers=evaluate.WORKERS,
            dynamic=not original,
            eval_seed=eval_seed,
            preset=name,
            **runtime,
        ),
    )
    with (folder / "process.log").open("w") as out:
        begin = time.monotonic_ns()
        subprocess.run(
            args, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=600
        )
        exit_ns = time.monotonic_ns()
    model = folder / "net.mpw"
    stats = evaluate.score(f"mpw:{model}", eval_seed, 1024, layers=1, output=folder / "episodes.csv.gz")
    verified = time.monotonic_ns()
    rows = [json.loads(x) for x in (folder / "train.jsonl").read_text().splitlines()]
    require(
        len(rows) == ROLLOUTS[name]
        and all(
            r["iter"] == i and r["steps"] == 512 * 32 * i and all(math.isfinite(v) for v in r.values())
            for i, r in enumerate(rows, 1)
        )
        and rows[-1]["steps"] == steps
        and "NaNs=NO" in (folder / "process.log").read_text(),
        "invalid training",
    )
    last = rows[-1]
    stats.update(
        ticks=[begin, exit_ns, verified],
        training_seed=seed,
        mpw_sha256=sha(model),
        steps=last["steps"],
        sps=last["sps"],
        engine_s=last["elapsed_s"],
        launch_to_exit_s=(exit_ns - begin) / 1e9,
        launch_to_score_s=(verified - begin) / 1e9,
    )
    dump(folder / "result.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--original", action="store_true", help="Use the historical four-worker schedule.")
    p.add_argument(
        "--preset",
        choices=tuple(ROLLOUTS),
        default="gpu-short",
        help="GPU-only with 172 (default), 213 or 320 rollouts, or hybrid with 213.",
    )
    a = p.parse_args()
    run(a.seed, a.out, original=a.original, name=a.preset)
