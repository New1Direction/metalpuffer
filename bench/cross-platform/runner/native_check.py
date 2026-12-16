"""Plays the evaluator check's checkpoints natively, to find where MetalPuffer's own evaluation and the evaluator part.

The evaluator check (runner/check_evaluator.py) compares `metalpuffer --eval`, which plays a checkpoint with the
trainer's GPU network in the Metal port of the env, with the evaluator, which plays it with MetalPuffer's CPU runtime
in the reference env. When their means part, the cause is in the env or elsewhere: the network's arithmetic, the
sampler, the protocol. The parity harness's --mode native (plan amendment 5) plays the evaluator's own CPU policy, with
its sampler and draws, in the Metal port and, paired, in the reference env, under the check's protocol. The reference
side must reproduce the check's evaluator result exactly. The paired difference is then the env's share of the gap,
and what remains belongs to everything else.

Development data: no plan registers this analysis.

Usage, from the repository root, with no other GPU work running:
    python3 bench/cross-platform/runner/native_check.py results/evaluator_check/<id>/report.json [--out DIR]
The report path is relative to bench/cross-platform. Writes report.json and one episodes CSV per checkpoint, by
default to results/evaluator_check/native-<utc>-<commit>.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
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

from runner import envinfo, evaluate, native_eval  # noqa: E402

HARNESS = XP / "build" / "breakout_parity_fma"
CONVERT_TIMEOUT_S = 600


def paired_interval(csv_path: Path, alpha: float = 0.05) -> dict:
    """Native minus reference score per env, from the harness's episodes CSV: its mean, SD and t interval."""
    with csv_path.open(newline="") as f:
        diffs = [float(r["native_score"]) - float(r["reference_score"]) for r in csv.DictReader(f)]
    lo, hi = stats.mean_ci_t(diffs, alpha)
    return {"envs": len(diffs), "mean": statistics.fmean(diffs), "sd": statistics.stdev(diffs),
            f"ci{round(100 * (1 - alpha))}": [lo, hi]}


def play_check(check: dict, protocol: dict, *, harness: Path, metalpuffer: Path, workdir: Path,
               csv_path: Path) -> dict:
    """One checked checkpoint played natively under protocol. Its conversion goes to workdir, never into the run."""
    ck = XP / check["checkpoint"]
    if envinfo.sha256_file(ck) != check["sha256"]:
        raise RuntimeError(f"{check['checkpoint']} is not the checkpoint the check evaluated")
    mpw = workdir / f"{check['run']}-{ck.name}.mpw"
    subprocess.run([str(metalpuffer), "--convert", str(ck), str(mpw)], cwd=REPO, check=True, capture_output=True,
                   timeout=CONVERT_TIMEOUT_S)
    spec = f"mpw:{mpw}"
    report = native_eval._scrubbed(native_eval._play(harness, spec, [], protocol, csv_path), spec,
                                   f"mpw:{check['checkpoint']}")
    out = {"run": check["run"], "checkpoint": check["checkpoint"], "sha256": check["sha256"],
           "evaluator": check["evaluator"]["score_mean"], "metalpuffer_eval": check["metalpuffer_eval"]["score_mean"]}
    if "result" not in report:
        return {**out, "report": report}
    reference = report["result"]["reference"]
    differing = [k for k in native_eval.REFERENCE_KEYS if reference.get(k) != check["evaluator"].get(k)]
    if differing:
        raise RuntimeError(f"{check['run']}: the reference side does not reproduce the check's evaluator "
                           f"({', '.join(differing)})")
    return {**out, "native": report["result"]["native"], "paired": paired_interval(csv_path),
            "divergence": native_eval.divergence(csv_path), "report": report}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("check_report", type=Path,
                    help="the evaluator check's report.json, relative to bench/cross-platform")
    ap.add_argument("--out", type=Path, help="report directory (default results/evaluator_check/native-<utc>-<commit>)")
    args = ap.parse_args(argv)
    source = json.loads((XP / args.check_report).read_text())
    protocol = source["rule"]["evaluator"]

    env = bp.environment()
    env.pop("reference_builds", None)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    commit = (env["metalpuffer_commit"] or "nogit")[:7]
    out = args.out or XP / "results" / "evaluator_check" / f"native-{stamp}-{commit}"
    out.mkdir(parents=True, exist_ok=False)

    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        for check in source["checks"]:
            csv_path = out / f"{check['run']}-{Path(check['checkpoint']).name}.episodes.csv"
            result = play_check(check, protocol, harness=HARNESS, metalpuffer=evaluate.METALPUFFER,
                                workdir=Path(tmp), csv_path=csv_path)
            checks.append(result)
            if "paired" in result:
                p = result["paired"]
                print(f"{result['run']}: evaluator {result['evaluator']:.3f} (reproduced by the reference side), "
                      f"native {result['native']['score_mean']:.3f}, metalpuffer --eval "
                      f"{result['metalpuffer_eval']:.3f}; native minus reference {p['mean']:+.3f} "
                      f"(95% CI {p['ci95'][0]:+.3f} to {p['ci95'][1]:+.3f})")
            else:
                print(f"{result['run']}: no score ({result['report'].get('error')})")

    report = {"schema_version": 1, "generated_utc": stamp, "environment": env,
              "source": {"file": str(args.check_report), "sha256": envinfo.sha256_file(XP / args.check_report)},
              "binaries": {"metalpuffer_sha256": envinfo.sha256_file(evaluate.METALPUFFER),
                           "harness_sha256": envinfo.sha256_file(HARNESS)},
              "protocol": protocol, "checks": checks}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"report: {out.relative_to(REPO)}/report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
