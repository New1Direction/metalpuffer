#!/usr/bin/env python3
"""The v2 ablation's run script (bench/v2/PLAN.md).

  ablate.py run --row NAME --seeds 301-305 [--save] -- <extra engine flags>
      Trains the matched Breakout workload plus the extra flags, once per seed, one run at a time. Logs go to
      bench/v2/runs/NAME/s<seed>/ (ignored by git); one record per seed goes to bench/v2/results/NAME.json.
  ablate.py score --row NAME [--workers N]
      Scores each saved final checkpoint with the cross-platform benchmark's evaluator ("final" protocol).
  ablate.py table
      Rewrites the generated table in ABLATION_V2.md from every results file.
  ablate.py gate phase1 --row NAME
      Prints PHASE 1 GATE: PASS or FAIL and why; exit status 0 only on PASS.
  ablate.py compare --base NAME --option NAME [--metric eval_score|train_return|sps] [--learning-check]
      Compares two rows seed by seed (paired.py). With --learning-check, prints LEARNING CHECK: PASS or FAIL
      (Phase 2: 12 paired seeds, no difference detected at p > 0.1); exit status 0 only on PASS.

A row's flags never change and a seed is never run twice in a row, so no result can be replaced by a better one.
Scores are raw Breakout scores: the engine's ep_return is the env's own score, and the evaluator's is the reference
env's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import paired

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RESULTS = HERE / "results"
DOC = HERE / "ABLATION_V2.md"
XP = REPO / "bench" / "cross-platform"
ENGINE = REPO / "metalpuffer"
RUNS_REL = "bench/v2/runs"  # relative to REPO, so that no record holds an absolute path
ENV_PLUGIN = "examples/puffer_breakout.metal"
MATCHED = ("--env-metal", ENV_PLUGIN, "--num-envs", "4096", "--bptt", "32", "--arch", "mingru", "--hidden", "32",
           "--layers", "4", "--minibatches", "2", "--epochs", "1", "--total-steps", "54919168",
           "--gamma", "0.96761483", "--gae-lambda", "0.982877254", "--clip-coef", "0.81228894",
           "--vf-coef", "3.46657705", "--ent-coef", "0.00489364704", "--max-grad-norm", "1.10759413")
STALL_BELOW = 20.0   # the benchmark's first threshold: a run that ends under it has stalled
REACH = 700.0        # the brief's score for "time to 700"
GATE_SCORE = 700.0   # Phase 1: the mean evaluator score over the gate seeds
GATE_SEEDS = tuple(range(401, 431))
RUN_TIMEOUT_S = 1800
SLEEP_JITTER_S = 1.0  # the wall clock and the awake clock are read a moment apart: less than this is not sleep
SPEED_P = 0.05  # a speedup counts only if the paired sign-flip test reaches this
NONFINITE = re.compile(r":\s*-?(nan|inf)\b", re.IGNORECASE)
TABLE_BEGIN, TABLE_END = "<!-- table:begin -->", "<!-- table:end -->"
TABLE_HEAD = ("| Row | Extra flags | Seeds | Training return: mean (range) | Evaluator score: mean (scored) "
              "| Steps/s: median | Swap in use | Failures | Commit |\n|---|---|---|---|---|---|---|---|---|")


def parse_seeds(text: str) -> list[int]:
    """'301-305' or '301,305,401-402' as a list of seeds."""
    seeds: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        if not first.strip().isdigit() or (last and not last.strip().isdigit()):
            raise ValueError(f"not a seed or a range of seeds: {part!r}")
        lo, hi = int(first), int(last) if last else int(first)
        if hi < lo:
            raise ValueError(f"a range that runs backwards: {part!r}")
        seeds.extend(range(lo, hi + 1))
    return seeds


def _finite(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def summarise(lines: list[str], stdout_tail: str) -> dict:
    """A run's figures from its train.jsonl lines and the engine's last line of output."""
    if not lines:
        raise ValueError("the run wrote no log line")
    nonfinite = "NaNs=YES" in stdout_tail or any(NONFINITE.search(text) for text in lines)
    rows = [json.loads(NONFINITE.sub(": null", text)) for text in lines]
    returns = [(r, _finite(r.get("ep_return"))) for r in rows]
    last, final = returns[-1]
    reached = next((r for r, value in returns if value is not None and value >= REACH), None)
    finite = [value for _, value in returns if value is not None]
    return {
        "steps": last["steps"],
        "train_return": final,
        "peak_return": max(finite) if finite else None,
        "sps": _finite(last.get("sps")),
        "wall_s": _finite(last.get("elapsed_s")),
        "train_700_s": _finite(reached.get("elapsed_s")) if reached else None,
        "train_700_steps": reached["steps"] if reached else None,
        "nonfinite": nonfinite or final is None,
        "stalled": final is None or final < STALL_BELOW,
    }


def load_row(results: Path, row: str) -> dict | None:
    path = results / f"{row}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _write_row(results: Path, data: dict) -> None:
    results.mkdir(parents=True, exist_ok=True)
    (results / f"{data['row']}.json").write_text(json.dumps(data, indent=1) + "\n")


def store(results: Path, row: str, flags: list[str], record: dict) -> dict:
    """Adds one seed's record to a row. A row's flags are fixed and a seed is recorded once."""
    current = load_row(results, row) or {"row": row, "flags": list(flags), "runs": []}
    if current["flags"] != list(flags):
        raise ValueError(f"row {row} was run with {current['flags']}, not {list(flags)}: use a new row name")
    if any(r["seed"] == record["seed"] for r in current["runs"]):
        raise ValueError(f"row {row} already has seed {record['seed']}: a run is never replaced")
    updated = {**current, "runs": sorted([*current["runs"], record], key=lambda r: r["seed"])}
    _write_row(results, updated)
    return updated


def gate_phase1(data: dict) -> tuple[bool, str]:
    """PLAN.md, Task 5: over the gate seeds, 30 runs, none non-finite or stalled, mean evaluator score >= 700."""
    runs = [r for r in data["runs"] if r["seed"] in GATE_SEEDS]
    if len(runs) != len(GATE_SEEDS):
        return False, f"{len(runs)} of {len(GATE_SEEDS)} gate seeds have run"
    bad = [r["seed"] for r in runs if r["nonfinite"] or r["stalled"] or r.get("exit_code", 0) != 0]
    if bad:
        return False, f"non-finite, stalled or stopped runs at seeds {bad}"
    unscored = [r["seed"] for r in runs if r.get("eval_score") is None]
    if unscored:
        return False, f"no evaluator score at seeds {unscored}"
    mean = statistics.fmean(r["eval_score"] for r in runs)
    text = f"mean evaluator score {mean:.1f} over {len(runs)} seeds (needs {GATE_SCORE:.0f})"
    return mean >= GATE_SCORE, text


def _mean_range(values: list[float]) -> str:
    return f"{statistics.fmean(values):.1f} ({min(values):.1f}–{max(values):.1f})"


def table_line(data: dict) -> str:
    runs = data["runs"]
    train = [r["train_return"] for r in runs if r.get("train_return") is not None]
    scores = [r["eval_score"] for r in runs if r.get("eval_score") is not None]
    slept = sum(1 for r in runs if r.get("asleep_s"))
    speeds = [r["sps"] for r in runs if r.get("sps") is not None and not r.get("asleep_s")]
    speed = f"{statistics.median(speeds) / 1e6:.2f}M" if speeds else "n/a"
    swaps = [r["swap_used_mb"] for r in runs if r.get("swap_used_mb") is not None]
    counts = (("non-finite", sum(r["nonfinite"] for r in runs)), ("stalled", sum(r["stalled"] for r in runs)),
              ("stopped early", sum(r.get("exit_code", 0) != 0 for r in runs)))
    failures = [f"{n} {name}" for name, n in counts if n]
    cells = [
        data["row"],
        f"`{' '.join(data['flags'])}`" if data["flags"] else "none",
        f"{len(runs)} ({runs[0]['seed']}–{runs[-1]['seed']})" if runs else "0",
        _mean_range(train) if train else "n/a",
        f"{statistics.fmean(scores):.1f} ({len(scores)} of {len(runs)})" if scores else "not scored",
        f"{speed} ({slept} slept, left out)" if slept else speed,
        f"{min(swaps):.0f}–{max(swaps):.0f} MB" if swaps else "n/a",
        ", ".join(failures) or "none",
        ", ".join(sorted({r["commit"] + ("+" if r.get("dirty") else "") for r in runs})),
    ]
    return "| " + " | ".join(cells) + " |"


def replace_table(doc: str, body: str) -> str:
    if TABLE_BEGIN not in doc or TABLE_END not in doc:
        raise ValueError("the document has no generated-table markers")
    before, rest = doc.split(TABLE_BEGIN, 1)
    return f"{before}{TABLE_BEGIN}\n{body}\n{TABLE_END}{rest.split(TABLE_END, 1)[1]}"


def _output(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def swap_used_mb() -> float | None:
    found = re.search(r"used = ([0-9.]+)M", _output(["sysctl", "-n", "vm.swapusage"]))
    return float(found.group(1)) if found else None


def build_state() -> dict:
    """What produced a run: the commit, whether engine sources differ from it, the binary and the shader sources."""
    sources = ["src", "shaders", "Makefile", ENV_PLUGIN]
    return {
        "commit": _output(["git", "rev-parse", "--short=7", "HEAD"]),
        "dirty": bool(_output(["git", "status", "--porcelain", "--", *sources])),
        "binary_sha256": _sha256([ENGINE]),
        "shaders_sha256": _sha256([*sorted(p for p in (REPO / "shaders").glob("*") if p.is_file()), REPO / ENV_PLUGIN]),
        "mp_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("MP_")},
    }


def record_of(seed: int, swap: float | None, save: bool, exit_code: int, lines: list[str], stdout_tail: str) -> dict:
    """One run's record. A run the engine stopped early (it exits 1 on a non-finite loss) is a result and is kept;
    a run that left no log line is a fault of the harness."""
    if not lines:
        raise RuntimeError(f"seed {seed}: engine exit {exit_code} and no log line")
    return {"seed": seed, "swap_used_mb": swap, "saved": save, "exit_code": exit_code,
            **summarise(lines, stdout_tail)}


def acceptance(base: dict, option: dict) -> tuple[bool, str]:
    """Whether a kernel or build-flag change may be kept for its speed: at every seed both rows ran clean and awake,
    saved the same checkpoint byte for byte and got the same evaluator score, and the paired speeds are higher beyond
    noise. The sign-flip test needs at least 6 seeds for that. Run the two rows interleaved (pair.sh)."""
    a, b = ({r["seed"]: r for r in data["runs"]} for data in (base, option))
    if a.keys() != b.keys() or len(a) < 2:
        return False, f"needs the same seeds in both rows, at least 2 (has {sorted(a)} and {sorted(b)})"
    for data in (base, option):
        for r in data["runs"]:
            where = f"{data['row']} s{r['seed']}"
            if r["nonfinite"] or r["stalled"] or r.get("exit_code", 0) != 0 or r.get("asleep_s"):
                return False, f"{where} did not run clean"
            if not r.get("checkpoint_sha256") or r.get("eval_score") is None or not r.get("sps"):
                return False, f"{where} lacks a checkpoint hash, an evaluator score or a speed: run --save, then score"
    for key, what in (("checkpoint_sha256", "checkpoints"), ("eval_score", "evaluator scores")):
        differ = [seed for seed in sorted(a) if a[seed][key] != b[seed][key]]
        if differ:
            return False, f"different {what} at seeds {differ}: other arithmetic, so use compare --learning-check"
    speed = paired.paired_comparison(base, option, "sps")
    text = (f"identical checkpoints and scores at {len(a)} seeds, mean speed "
            f"x{speed['option_mean'] / speed['base_mean']:.4f} (p = {speed['signflip_p']:.3g}, needs <= {SPEED_P})")
    return speed["mean_diff"] > 0 and speed["signflip_p"] <= SPEED_P, text


def asleep_seconds(wall_s: float, awake_s: float) -> float:
    """How long the Mac slept during a run: the wall clock keeps running in sleep, the awake clock does not."""
    gap = wall_s - awake_s
    return round(gap, 1) if gap >= SLEEP_JITTER_S else 0.0


def engine_command(row: str, seed: int, extra: list[str], save: bool) -> list[str]:
    """The engine's command for one run, relative to REPO. caffeinate holds off idle, disk and system sleep while it
    runs: a Mac that sleeps mid-run gives the run's wall time, and so its speed, time the engine never used. It
    cannot hold off every sleep (a thermal emergency in a dark wake overrides it), so run_one also measures it."""
    rel = f"{RUNS_REL}/{row}/s{seed}"
    cmd = ["caffeinate", "-ims", str(ENGINE), *MATCHED, *extra, "--seed", str(seed), "--no-tui",
           "--log", f"{rel}/train.jsonl"]
    return cmd + (["--save", f"{rel}/ck"] if save else [])


def run_one(row: str, seed: int, extra: list[str], save: bool) -> dict:
    rel = f"{RUNS_REL}/{row}/s{seed}"
    (REPO / rel).mkdir(parents=True, exist_ok=False)
    swap = swap_used_mb()
    wall, awake = time.time(), time.clock_gettime(time.CLOCK_UPTIME_RAW)
    done = subprocess.run(engine_command(row, seed, extra, save), cwd=REPO, capture_output=True, text=True,
                          timeout=RUN_TIMEOUT_S)
    asleep = asleep_seconds(time.time() - wall, time.clock_gettime(time.CLOCK_UPTIME_RAW) - awake)
    (REPO / rel / "stdout.log").write_text(done.stdout + done.stderr)
    log = REPO / rel / "train.jsonl"
    lines = log.read_text().splitlines() if log.exists() else []
    ck = REPO / rel / "ck"
    return {**record_of(seed, swap, save, done.returncode, lines, done.stdout[-600:]), "asleep_s": asleep,
            "checkpoint_sha256": _sha256([ck]) if save and ck.is_file() else None}


def cmd_run(args: argparse.Namespace) -> int:
    extra = [a for a in args.extra if a != "--"]
    state = build_state()
    for seed in parse_seeds(args.seeds):
        record = {**run_one(args.row, seed, extra, args.save), **state}
        store(RESULTS, args.row, extra, record)
        flags = [name for name in ("nonfinite", "stalled") if record[name]]
        flags += [f"exit {record['exit_code']}"] if record["exit_code"] else []
        flags += [f"SLEPT {record['asleep_s']} s: speed not valid"] if record["asleep_s"] else []
        print(f"{args.row} s{seed}: return {record['train_return']} peak {record['peak_return']} "
              f"sps {record['sps']:.0f} {' '.join(flags)}", flush=True)
    return 0


def _score_one(row: str, record: dict, protocol: dict) -> dict:
    sys.path.insert(0, str(XP))
    from runner import evaluate  # the cross-platform benchmark's evaluator driver

    path = REPO / RUNS_REL / row / f"s{record['seed']}" / "ck"
    ck = evaluate.Checkpoint(path, record["steps"], path.stat().st_mtime, True)
    evaluate._convert(ck, ENGINE)
    result = evaluate.evaluate_one(evaluate.EVALUATOR, "metalpuffer", ck, {}, protocol)
    return {**record, "eval_score": evaluate.score(result), "eval": result}


def final_protocol() -> dict:
    """The cross-platform benchmark's protocol for scoring a final checkpoint."""
    return json.loads((XP / "configs" / "tracks.json").read_text())["eval"]["final"]


def cmd_score(args: argparse.Namespace) -> int:
    data = load_row(RESULTS, args.row)
    if data is None:
        raise SystemExit(f"no results for row {args.row}")
    protocol = final_protocol()
    todo = [r for r in data["runs"] if r.get("saved") and "eval" not in r and r.get("exit_code", 0) == 0]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        scored = {r["seed"]: r for r in pool.map(lambda r: _score_one(args.row, r, protocol), todo)}
    _write_row(RESULTS, {**data, "runs": [scored.get(r["seed"], r) for r in data["runs"]]})
    for seed, record in sorted(scored.items()):
        print(f"{args.row} s{seed}: evaluator {record['eval_score']} (training return {record['train_return']})")
    return 0


def cmd_table(_: argparse.Namespace) -> int:
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
    body = "\n".join([TABLE_HEAD, *(table_line(r) for r in rows)])
    DOC.write_text(replace_table(DOC.read_text(), body))
    print(f"{len(rows)} rows written to {DOC.relative_to(REPO)}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    data = load_row(RESULTS, args.row)
    ok, why = gate_phase1(data) if data else (False, f"no results for row {args.row}")
    print(f"PHASE 1 GATE: {'PASS' if ok else 'FAIL'}: {why}")
    return 0 if ok else 1


def cmd_accept(args: argparse.Namespace) -> int:
    rows = [load_row(RESULTS, name) for name in (args.base, args.option)]
    ok, why = acceptance(*rows) if all(rows) else (False, "no results for one of the rows")
    print(f"ACCEPT: {'PASS' if ok else 'FAIL'}: {why}")
    return 0 if ok else 1


def cmd_compare(args: argparse.Namespace) -> int:
    if args.learning_check and args.metric == "sps":
        print("compare: --learning-check needs a score metric: a faster run is not a run that learns", file=sys.stderr)
        return 2
    rows = {name: load_row(RESULTS, name) for name in (args.base, args.option)}
    absent = [name for name, data in rows.items() if data is None]
    if absent:
        print(f"compare: no results for row {', '.join(absent)}", file=sys.stderr)
        return 2
    try:
        result = paired.paired_comparison(rows[args.base], rows[args.option], args.metric)
    except ValueError as err:
        print(f"compare: {err}", file=sys.stderr)
        return 2
    print(paired.report(result))
    if not args.learning_check:
        return 0
    kept, why = paired.learning_kept(result)
    print(f"LEARNING CHECK: {'PASS' if kept else 'FAIL'}: {why}")
    return 0 if kept else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--row", required=True)
    run.add_argument("--seeds", required=True)
    run.add_argument("--save", action="store_true", help="keep the final checkpoint, for `score`")
    run.add_argument("extra", nargs=argparse.REMAINDER, help="-- then extra engine flags")
    run.set_defaults(func=cmd_run)
    score = sub.add_parser("score")
    score.add_argument("--row", required=True)
    score.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    score.set_defaults(func=cmd_score)
    sub.add_parser("table").set_defaults(func=cmd_table)
    gate = sub.add_parser("gate")
    gate.add_argument("phase", choices=["phase1"])
    gate.add_argument("--row", required=True)
    gate.set_defaults(func=cmd_gate)
    accept = sub.add_parser("accept", help="keep a kernel or build-flag change: same checkpoints and scores, faster")
    accept.add_argument("--base", required=True)
    accept.add_argument("--option", required=True)
    accept.set_defaults(func=cmd_accept)
    compare = sub.add_parser("compare")
    compare.add_argument("--base", required=True)
    compare.add_argument("--option", required=True)
    compare.add_argument("--metric", choices=["eval_score", "train_return", "sps"], default="eval_score")
    compare.add_argument("--learning-check", action="store_true")
    compare.set_defaults(func=cmd_compare)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
