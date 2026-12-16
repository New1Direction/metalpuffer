"""The learning-quality check's analysis (optimization/PLAN.md, change 1): each seed's final score with the engine
option against the frozen confirmatory run of the same seed, and the plan's three conditions for keeping the option.

Run from the repository root, after the option's session is evaluated (runner/evaluate.py):
    python3 bench/cross-platform/optimization/learning_compare.py --baseline <confirmatory session> \\
        --option <learning-check session> --out <dir>
Writes <dir>/learning_check.json and <dir>/learning_check.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import comparisons, stats  # noqa: E402
from analysis.runs import Run, load_session  # noqa: E402
from runner import jobs  # noqa: E402

KIND = "tuned"
REACH = 50.0  # condition (b): every run reaches this score, as all 30 baseline runs did
MARGIN = -30.0  # condition (c): the 95% t interval's lower bound must lie above this
THRESHOLDS = (20.0, 50.0, 100.0)
N_BOOT = 20_000
NAN_FREE = "NaNs=NO"  # the engine's own flag in its final line
OPTION = {"MP_MPS_GEMM": "1"}  # the engine option under check
ENGAGED = "MP_MPS_GEMM: fp16 training products in MPS"  # what the engine prints when it takes the option's path
EVALUATOR_SHA256 = "325e9821d40668e4d890d8535198f98af18e8644a05a2b69ab8811d22ae98665"  # the plan's evaluator build
EVAL_MODE = "all"  # every checkpoint scored, as the confirmatory runs were


def input_problems(pairs: Sequence[tuple[Run, Run]], seeds: Sequence[int], stdouts: Mapping[int, str],
                   options: Mapping[int, dict | None], evaluations: Mapping[str, dict | None],
                   protocol: dict) -> list[str]:
    """Every way the runs differ from the ones the plan describes; empty when they match it. A verdict on other runs
    would be a verdict on something else, so main() refuses to give one."""
    problems = []
    have = [o.seed for _, o in pairs]
    if have != list(seeds):
        problems.append(f"the option's runs are not the planned seeds: missing {sorted(set(seeds) - set(have))}, "
                        f"unplanned {sorted(set(have) - set(seeds))}")
    for _, o in pairs:
        if options.get(o.seed) != OPTION:
            problems.append(f"seed {o.seed}: launched with engine options {options.get(o.seed)}, not {OPTION}")
        if ENGAGED not in stdouts.get(o.seed, ""):
            problems.append(f"seed {o.seed}: the engine never reported taking the option's path")
    for label, ev in evaluations.items():
        if ev is None:
            problems.append(f"{label}: not evaluated")
            continue
        if ev.get("evaluator", {}).get("sha256") != EVALUATOR_SHA256:
            problems.append(f"{label}: scored by an evaluator build other than the plan's")
        if ev.get("protocol") != protocol:
            problems.append(f"{label}: scored with a protocol other than the benchmark's")
        if ev.get("mode") != EVAL_MODE:
            problems.append(f"{label}: evaluated in mode {ev.get('mode')!r}, not {EVAL_MODE!r}")
    return problems


def pair_runs(baseline: Sequence[Run], option: Sequence[Run]) -> list[tuple[Run, Run]]:
    """The option's runs of the arm, each with the baseline run of its seed, in seed order."""
    base = {r.seed: r for r in baseline if r.kind == KIND}
    mine = {r.seed: r for r in option if r.kind == KIND}
    if not mine:
        raise ValueError(f"the option's session has no {KIND} runs")
    missing = sorted(set(mine) - set(base))
    if missing:
        raise ValueError(f"no baseline run for seeds {missing}")
    return [(base[s], mine[s]) for s in sorted(mine)]


def stable(run: Run, stdout: str) -> bool:
    """Condition (a) for one run: it exited normally, the engine logged no non-finite value, and every checkpoint
    could be scored (a diverged policy cannot)."""
    return (run.returncode == 0 and run.killed_reason is None and NAN_FREE in stdout
            and run.final_score is not None and all(c.score is not None for c in run.checkpoints))


def differences(pairs: Sequence[tuple[Run, Run]]) -> list[float]:
    """Option minus baseline final score per seed, rounded to 10^-9 as the plan says."""
    out = []
    for b, o in pairs:
        if b.final_score is None or o.final_score is None:
            raise ValueError(f"seed {o.seed}: a run has no final score")
        out.append(o.final_score - b.final_score)
    return stats.snapped(out)


def verdict(pairs: Sequence[tuple[Run, Run]], stdouts: Mapping[int, str]) -> dict:
    option = [o for _, o in pairs]
    unstable = [r.seed for r in option if not stable(r, stdouts.get(r.seed, ""))]
    if unstable:
        return {"keep": False, "unstable_seeds": unstable, "missed_50": None, "t": None}
    d = differences(pairs)
    t = stats.paired_t(d)
    missed = [r.seed for r in option if r.first_reaching(REACH) is None]
    return {"keep": not missed and t["ci"][0] > MARGIN, "unstable_seeds": [], "missed_50": missed, "t": t,
            "mean_difference": statistics.fmean(d), "differences": d,
            "bca_ci95": stats.bootstrap_ci(d, n_boot=N_BOOT, seed=0, method="bca"),
            "signflip_p": stats.signflip_test(d)}


def describe_arm(runs: Sequence[Run]) -> dict:
    thresholds = {}
    for thr in THRESHOLDS:
        s = comparisons.summarize_threshold(runs, thr)
        thresholds[str(int(thr))] = {"reached": s["reached"], "km_median": s["km_median"],
                                     "median_steps": (s["steps_to_threshold"] or {}).get("median")}
    rates = [r.steady_sps for r in runs if r.steady_sps is not None]
    return {"n": len(runs), "final_score": stats.describe([r.final_score for r in runs if r.final_score is not None]),
            "steady_sps_median": statistics.median(rates) if rates else None, "thresholds": thresholds}


def report_md(result: dict) -> str:
    v, base, opt = result["verdict"], result["baseline"], result["option"]
    lines = ["# Learning-quality check of MP_MPS_GEMM=1 (optimization/PLAN.md)", ""]
    if v["unstable_seeds"]:
        lines += [f"**Not kept:** runs of seeds {v['unstable_seeds']} diverged, logged a non-finite value or have an "
                  "unscored checkpoint (measured).", ""]
        return "\n".join(lines) + "\n"
    lo, hi = v["t"]["ci"]
    blo, bhi = v["bca_ci95"]
    lines += [f"**{'Kept' if v['keep'] else 'Not kept'}** by the plan's three conditions:",
              "- (a) no run diverged or logged a non-finite value (measured);",
              f"- (b) runs that never reached 50: {v['missed_50'] or 'none'} (measured);",
              f"- (c) final score, option minus baseline, per seed: mean {v['mean_difference']:+.2f}, 95% t interval "
              f"{lo:+.2f} to {hi:+.2f}, against the margin {MARGIN:+.0f} (calculated).", "",
              f"BCa interval {blo:+.2f} to {bhi:+.2f}; sign-flip p = {v['signflip_p']:.4f}; t = {v['t']['t']:.2f} "
              f"(calculated).", "",
              "| | Baseline (frozen, default path) | MP_MPS_GEMM=1 |", "|---|---|---|",
              f"| Runs | {base['n']} | {opt['n']} |",
              f"| Final score, mean (SD) | {base['final_score']['mean']:.2f} ({base['final_score']['sd']:.2f}) | "
              f"{opt['final_score']['mean']:.2f} ({opt['final_score']['sd']:.2f}) |",
              f"| Steady-state agent steps/s, median | {base['steady_sps_median'] / 1e6:.4f}M | "
              f"{opt['steady_sps_median'] / 1e6:.4f}M |"]
    for thr in ("20", "50", "100"):
        b, o = base["thresholds"][thr], opt["thresholds"][thr]
        lines.append(f"| Reached {thr}; KM median time | {b['reached']}/{base['n']}; {_km(b)} | "
                     f"{o['reached']}/{opt['n']}; {_km(o)} |")
    lines += ["", "Final scores and threshold times are measured; differences, intervals and tests are calculated. "
              "The table's rows other than the final score are descriptive (the plan)."]
    return "\n".join(lines) + "\n"


def _json_or_none(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _km(t: dict) -> str:
    median = t["km_median"].get("median") if t["km_median"] else None
    return "not reached" if median is None else f"{median:.1f} s"


def main() -> int:
    ap = argparse.ArgumentParser(description="The learning-quality check's analysis (optimization/PLAN.md).")
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--option", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tracks = jobs.load_tracks()
    budget = lambda batch: jobs.budget_steps(tracks, batch)  # noqa: E731
    first, last = tracks["seeds"]["confirmatory"]
    option = load_session(args.option, budget)
    pairs = pair_runs(load_session(args.baseline, budget).runs, option.runs)
    stdouts = {o.seed: (args.option / o.job_id / "stdout.log").read_text(errors="replace") for _, o in pairs}
    options = {o.seed: json.loads((args.option / o.job_id / "job.json").read_text()).get("engine_options")
               for _, o in pairs}
    evaluations = {f"{side}/{r.job_id}": _json_or_none(root / r.job_id / "evals.json")
                   for b, o in pairs for side, root, r in (("baseline", args.baseline, b), ("option", args.option, o))}
    problems = input_problems(pairs, range(first, last + 1), stdouts, options, evaluations, tracks["eval"])
    if problems:
        raise SystemExit("These are not the runs the plan describes, so there is no verdict:\n- " + "\n- ".join(problems))
    result = {"verdict": verdict(pairs, stdouts), "baseline": describe_arm([b for b, _ in pairs]),
              "option": describe_arm([o for _, o in pairs]), "seeds": [o.seed for _, o in pairs],
              "interrupted_attempts": option.interrupted}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "learning_check.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    (args.out / "learning_check.md").write_text(report_md(result))
    print((args.out / "learning_check.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
