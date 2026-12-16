"""Checks the independent evaluator against MetalPuffer's own evaluation of the same checkpoints.

The evaluator (eval/breakout_eval.c) scores a MetalPuffer checkpoint with MetalPuffer's CPU runtime
(runtime/puffernet.h) in the reference env, PufferLib's breakout.cu compiled for the CPU. `metalpuffer --eval
--stochastic` plays the same checkpoint with the trainer's own GPU network, in fp16 as it trained, in the Metal port of
the env. Both sample each action from the policy's softmax. If the evaluator misread a checkpoint, or the CPU runtime
computed a different policy from the trainer's, the two mean scores would part.

Pass rule, fixed on 2026-12-16 before the first run: for each checkpoint, a TOST equivalence test at alpha 0.05 on the
difference in mean score (MetalPuffer's --eval minus the evaluator), with margins of 5% of the evaluator's mean either
way. MetalPuffer's eval must also finish every episode it was asked for. The check passes when every checkpoint does.
The report is written whichever way it goes.

Known bias: MetalPuffer's --eval keeps the first N episodes to finish across its envs. Episodes still running at the
end are left out, and those tend to be the long ones. The evaluator plays exactly one episode per env. With 200 episodes
per env, the episodes left out are about 0.5% of the total, so the bias is far inside the margin.

Usage, from the repository root, with no other GPU work running:
    python3 bench/cross-platform/runner/check_evaluator.py [--checkpoint RUN_DIR NAME]... [--out DIR]
RUN_DIR is a run directory holding job.json, relative to bench/cross-platform; NAME is a checkpoint file in it.
Exit status 0 when every checkpoint passes, 1 when any fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
XP = HERE.parent
REPO = XP.parent.parent
sys.path.insert(0, str(XP))
sys.path.insert(0, str(XP / "analysis"))
sys.path.insert(0, str(XP / "parity"))

import run_breakout_parity as bp  # noqa: E402
import stats  # noqa: E402

from runner import envinfo, evaluate  # noqa: E402

GPU_ENVS = 64
EPISODES_PER_ENV = 200
EVALUATOR_ENVS = 4096
SEED = 900003  # no protocol uses it: learning curves use 900001 and final scores 900002
MAX_STEPS = 36000  # the protocol's step cap
MARGIN = 0.05  # of the evaluator's mean, either way
ALPHA = 0.05
ENV_FLAGS = ["--env-metal", "examples/puffer_breakout.metal", "--no-tui"]
ARCH_FLAGS = ("--arch", "--hidden", "--layers")
DEFAULT_CHECKPOINTS = (("runs/metal/tuning-20261216/trial-10", "ck.000037748736"),
                       ("runs/metal/tuning-20261216/trial-08", "ck"))
TIMEOUT_S = 3600

NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
EVAL_HEAD = re.compile(rf"\[metalpuffer\] Eval (?P<env>\S+) \((?P<mode>[^)]*)\): (?P<episodes>\d+) episodes in "
                       rf"(?P<seconds>{NUM})s")
EVAL_RETURN = re.compile(rf"return = (?P<mean>{NUM}) \+/- (?P<sd>{NUM})\s+\[min=(?P<min>{NUM}), max=(?P<max>{NUM})\]"
                         rf"\s+\|\s+mean_len = (?P<len>{NUM})")


def parse_metalpuffer_eval(stdout: str) -> dict:
    """The summary src/ppo.mm prints after --eval, with its population SD converted to the sample SD."""
    head, ret = EVAL_HEAD.search(stdout), EVAL_RETURN.search(stdout)
    if head is None or ret is None:
        raise ValueError("no eval summary in MetalPuffer's output")
    if "stochastic" not in head["mode"].split(", "):
        raise ValueError(f"MetalPuffer's eval was not stochastic: {head['mode']}")
    n = int(head["episodes"])
    if n < 2:
        raise ValueError(f"MetalPuffer's eval finished {n} episodes; the comparison needs at least 2")
    return {"mode": head["mode"], "episodes": n, "seconds": float(head["seconds"]),
            "score_mean": float(ret["mean"]), "score_sd": float(ret["sd"]) * math.sqrt(n / (n - 1)),
            "score_min": float(ret["min"]), "score_max": float(ret["max"]), "steps_mean": float(ret["len"])}


def arch_args(config_args: list[str]) -> list[str]:
    """The flags that fix the network's shape, from a run's training arguments."""
    out: list[str] = []
    for flag in ARCH_FLAGS:
        if flag not in config_args or config_args.index(flag) + 1 >= len(config_args):
            raise ValueError(f"the run's arguments have no {flag}")
        out += [flag, config_args[config_args.index(flag) + 1]]
    return out


def verdict(gpu: dict, evaluator: dict) -> dict:
    """TOST on mean(gpu) - mean(evaluator), margins of MARGIN times the evaluator's mean either way."""
    half = MARGIN * abs(evaluator["score_mean"])
    test = stats.tost_welch_summary(evaluator["score_mean"], evaluator["score_sd"], evaluator["episodes"],
                                    gpu["score_mean"], gpu["score_sd"], gpu["episodes"], -half, half, alpha=ALPHA)
    return {"margin": (-half, half), **test}


def _scrub(text: str) -> str:
    return text.replace(str(REPO), ".")


def _run(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    done = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=TIMEOUT_S)
    if done.returncode != 0:
        raise RuntimeError(f"{what} failed with status {done.returncode}: {_scrub(done.stderr.strip())[-2000:]}")
    return done


def evaluator_score(mpw: Path) -> dict:
    result = json.loads(_run([str(evaluate.EVALUATOR), "--policy", f"mpw:{mpw}", "--envs", str(EVALUATOR_ENVS),
                              "--episodes-per-env", "1", "--seed", str(SEED), "--max-steps", str(MAX_STEPS)],
                             "the evaluator").stdout)
    result.pop("policy", None)  # a temporary path
    return result


def metalpuffer_score(ck: Path, arch: list[str]) -> tuple[dict, str]:
    done = _run([str(evaluate.METALPUFFER), *ENV_FLAGS, *arch, "--eval", str(ck), "--stochastic",
                 "--episodes", str(GPU_ENVS * EPISODES_PER_ENV), "--num-envs", str(GPU_ENVS), "--seed", str(SEED)],
                "metalpuffer --eval")
    return parse_metalpuffer_eval(done.stdout), _scrub(done.stdout)


def check(run_dir: Path, name: str, workdir: Path) -> tuple[dict, str]:
    job = json.loads((run_dir / "job.json").read_text())["job"]
    ck, arch = run_dir / name, arch_args(job["config_args"])
    mpw = workdir / f"{run_dir.name}-{name}.mpw"
    _run([str(evaluate.METALPUFFER), "--convert", str(ck), str(mpw)], "metalpuffer --convert")
    cpu = evaluator_score(mpw)
    gpu, log = metalpuffer_score(ck, arch)
    complete = gpu["episodes"] >= GPU_ENVS * EPISODES_PER_ENV
    test = verdict(gpu, cpu)
    return {"run": job["job_id"], "checkpoint": str(ck.relative_to(XP)), "sha256": envinfo.sha256_file(ck),
            "arch": arch, "evaluator": cpu, "metalpuffer_eval": {**gpu, "complete": complete}, "tost": test,
            "passed": bool(test["equivalent"] and complete)}, log


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--checkpoint", nargs=2, action="append", metavar=("RUN_DIR", "NAME"),
                    help="a run directory, relative to bench/cross-platform, and a checkpoint in it")
    ap.add_argument("--out", type=Path, help="report directory (default results/evaluator_check/<utc>-<commit>)")
    args = ap.parse_args(argv)
    pairs = [(XP / d, n) for d, n in (args.checkpoint or DEFAULT_CHECKPOINTS)]
    for run_dir, name in pairs:
        if not (run_dir / name).is_file() or not (run_dir / "job.json").is_file():
            ap.error(f"{run_dir / name} or its job.json is missing")

    env = bp.environment()
    env.pop("reference_builds", None)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or XP / "results" / "evaluator_check" / f"{stamp}-{(env['metalpuffer_commit'] or 'nogit')[:7]}"
    out.mkdir(parents=True, exist_ok=False)

    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        for run_dir, name in pairs:
            result, log = check(run_dir, name, Path(tmp))
            (out / f"{result['run']}-{name}.metalpuffer_eval.log").write_text(log)
            checks.append(result)
            t = result["tost"]
            print(f"{'pass' if result['passed'] else 'FAIL'}  {result['run']} {name}: evaluator "
                  f"{result['evaluator']['score_mean']:.3f}, metalpuffer --eval "
                  f"{result['metalpuffer_eval']['score_mean']:.3f}, diff {t['diff']:+.3f} "
                  f"(90% CI {t['ci'][0]:+.3f} to {t['ci'][1]:+.3f}, margin ±{t['margin'][1]:.3f})")

    report = {"schema_version": 1, "generated_utc": stamp, "environment": env,
              "binaries": {"metalpuffer_sha256": envinfo.sha256_file(evaluate.METALPUFFER),
                           "evaluator_sha256": envinfo.sha256_file(evaluate.EVALUATOR)},
              "rule": {"test": "TOST, Welch, on mean(metalpuffer --eval) - mean(evaluator)", "alpha": ALPHA,
                       "margin": f"{MARGIN:.0%} of the evaluator's mean either way",
                       "metalpuffer_eval": {"envs": GPU_ENVS, "episodes": GPU_ENVS * EPISODES_PER_ENV, "seed": SEED,
                                            "sampling": "stochastic"},
                       "evaluator": {"envs": EVALUATOR_ENVS, "episodes_per_env": 1, "seed": SEED,
                                     "max_steps": MAX_STEPS}},
              "checks": checks, "passed": all(c["passed"] for c in checks)}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"report: {out.relative_to(REPO)}/report.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
