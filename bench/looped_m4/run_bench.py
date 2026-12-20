#!/usr/bin/env python3
"""Reproduce the Apple M4 Breakout comparison. See README.md for the experiment protocol.

Build each pinned revision in isolation and train one arm at a time. Score final checkpoints
on the reference CPU evaluator after all timed runs. Use --dry-run to inspect the schedule.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / "bench" / "v2"))
sys.path.insert(0, str(REPO / "bench" / "cross-platform"))

import ablate  # noqa: E402
import paired  # noqa: E402
from runner import evaluate  # noqa: E402

ENV_PLUGIN = "examples/puffer_breakout.metal"
RESULTS_DIR = HERE / "results"
RUNS_DIR = HERE / "runs"

BASE_ENV_ARGS = (
    "--env-metal", ENV_PLUGIN,
    "--num-envs", "4096",
    "--bptt", "32",
    "--minibatches", "2",
    "--epochs", "1",
    "--total-steps", "54919168",
    "--gamma", "0.96761483",
    "--gae-lambda", "0.982877254",
    "--clip-coef", "0.81228894",
    "--vf-coef", "3.46657705",
    "--ent-coef", "0.00489364704",
    "--max-grad-norm", "1.10759413",
    "--clamp-rewards",
    "--vf-clip-coef", "4.97819614",
    "--gae-recompute",
    "--opt", "muon",
    "--muon-lr", "0.0627130643",
    "--muon-momentum", "0.869982362",
    "--lr-schedule", "cosine",
    "--no-adv-norm",
    "--lr", "0.1",
)

FINAL = ablate.final_protocol()


def parse_seeds(text: str) -> list[int]:
    seeds = ablate.parse_seeds(text)
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate seed")
    return seeds


def _cmd_out(cmd: list[str]) -> str:
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return p.stdout.strip()


def swap_used_mb() -> float | None:
    m = re.search(r"used = ([0-9.]+)M", _cmd_out(["sysctl", "-n", "vm.swapusage"]))
    return float(m.group(1)) if m else None


def thermal_state() -> str:
    out = _cmd_out(["pmset", "-g", "therm"])
    for line in out.splitlines():
        if "CPU_Speed_Limit" in line or "warning" in line.lower():
            return line.strip()
    return out or "unavailable"


def gate_source(source: str, gate: float) -> str:
    """Change only the initial gate in a temporary experimental build."""
    original = "const float g_init = 1.0f / std::sqrt(static_cast<float>(loop_depth));"
    if source.count(original) != 1 or not isinstance(gate, (float, int)) or not math.isfinite(gate):
        raise ValueError("expected a single residual gate initializer and a finite value")
    return source.replace(original, f"const float g_init = {float(gate)!r}f;")


def build_snapshot(root: Path, revision: str, gate: float | None = None) -> Path:
    """Build a named revision with its own shaders. Never change the user's checkout."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("the benchmark requires a full commit id")
    dest = root / (revision if gate is None else f"{revision}_gate_{float(gate)}")
    dest.mkdir()
    archive = dest / "source.tar"
    subprocess.run(["git", "archive", "-o", str(archive), revision, "Makefile", "src", "shaders",
                    "envs", "examples", "runtime"], check=True, cwd=REPO)
    subprocess.run(["tar", "-xf", str(archive)], cwd=dest, check=True)
    archive.unlink()
    if gate is not None:
        file = dest / "src/network.mm"
        file.write_text(gate_source(file.read_text(), gate))
    subprocess.run(["make", "-j4", "metalpuffer"], cwd=dest, check=True)
    return dest / "metalpuffer"


def orders(spec: dict, seeds: list[int]) -> list[list[str]]:
    """Preserve the historical shuffle for replays. Balance new runs in randomized Latin squares."""
    names = [arm["name"] for arm in spec["arms"]]
    if not names or len(set(names)) != len(names) or any(
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) for name in names):
        raise ValueError("need unique arm names without path components")
    key = spec["order_seed"]
    plan = []
    if spec.get("order") == "recorded":
        for idx, seed in enumerate(seeds):
            row = names.copy()
            random.Random(key + seed * 1009 + idx).shuffle(row)
            plan.append(row)
        return plan
    rng = random.Random(key)
    while len(plan) < len(seeds):
        rng.shuffle(names)
        block = [names[i:] + names[:i] for i in range(len(names))]
        rng.shuffle(block)
        plan.extend(block)
    return plan[:len(seeds)]


def percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def parse_time_l(stderr_text: str) -> dict:
    rss_m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    foot_m = re.search(r"(\d+)\s+peak memory footprint", stderr_text)
    cpu_m = re.search(r"([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys", stderr_text)
    return {
        "peak_rss_mb": round(int(rss_m.group(1)) / (1024.0 * 1024.0), 2) if rss_m else None,
        "peak_footprint_mb": round(int(foot_m.group(1)) / (1024.0 * 1024.0), 2) if foot_m else None,
        "user_cpu_s": float(cpu_m.group(2)) if cpu_m else None,
        "sys_cpu_s": float(cpu_m.group(3)) if cpu_m else None,
    }


def parse_train_jsonl(jsonl_path: Path, stdout_text: str) -> dict:
    lines = jsonl_path.read_text().splitlines() if jsonl_path.exists() else []
    if not lines:
        raise RuntimeError(f"No JSONL lines written to {jsonl_path}")
    metrics = ablate.summarise(lines, stdout_text)
    rows = [json.loads(ablate.NONFINITE.sub(": null", t)) for t in lines]
    if any(r["iter"] != i or r["steps"] != i * rows[0]["steps"] for i, r in enumerate(rows, 1)):
        raise ValueError(f"missing or out-of-order iterations in {jsonl_path}")
    first, last = rows[0], rows[-1]
    warm_rows = rows[1:] or rows
    steady_rows = rows[max(1, len(rows) // 10):] or rows
    if any(not math.isfinite(v) for row in rows for v in row.values() if isinstance(v, float)):
        raise ValueError("non-finite JSON number")

    warmup_s = float(first["elapsed_s"])
    engine_wall_s = float(last["elapsed_s"])
    warm_train_s = engine_wall_s - warmup_s if len(rows) > 1 else engine_wall_s
    if warm_train_s <= 0 or warmup_s <= 0:
        raise ValueError("invalid engine timing")
    warm_steps = int(last["steps"]) - (int(first["steps"]) if len(rows) > 1 else 0)
    warm_sps = warm_steps / warm_train_s if warm_steps > 0 else float(last["sps"])

    roll_ms = [float(r["rollout_ms"]) for r in warm_rows if "rollout_ms" in r]
    gae_ms = [float(r["gae_ms"]) for r in warm_rows if "gae_ms" in r]
    trn_ms = [float(r["train_ms"]) for r in warm_rows if "train_ms" in r]
    syn_ms = [float(r["sync_ms"]) for r in warm_rows if "sync_ms" in r]

    t700_s = metrics["train_700_s"]
    t700_warm_s = t700_s - warmup_s if t700_s is not None and t700_s > warmup_s else t700_s
    metrics.pop("wall_s")
    return {
        **metrics,
        "iters": len(rows),
        "warm_sps": warm_sps,
        "peak_sps": max(float(r["sps"]) for r in steady_rows),
        "engine_wall_s": engine_wall_s,
        "warmup_iter1_s": warmup_s,
        "warm_train_s": warm_train_s,
        "train_700_warm_s": t700_warm_s,
        "reached_700": t700_s is not None,
        "rollout_ms_mean": statistics.fmean(roll_ms) if roll_ms else None,
        "gae_ms_mean": statistics.fmean(gae_ms) if gae_ms else None,
        "train_ms_mean": statistics.fmean(trn_ms) if trn_ms else None,
        "sync_ms_mean": statistics.fmean(syn_ms) if syn_ms else None,
        "rollout_total_s": sum(float(r.get("rollout_ms", 0.0)) for r in rows) / 1e3,
        "gae_total_s": sum(float(r.get("gae_ms", 0.0)) for r in rows) / 1e3,
        "train_total_s": sum(float(r.get("train_ms", 0.0)) for r in rows) / 1e3,
        "sync_total_s": sum(float(r.get("sync_ms", 0.0)) for r in rows) / 1e3,
    }


def score_run(engine: Path, ck: Path, record: dict) -> dict:
    """Use the repository's final CPU protocol and keep the original evaluator output."""
    checkpoint = evaluate.Checkpoint(ck, record["steps"], ck.stat().st_mtime, True)
    mpw = ck.with_suffix(".mpw")
    subprocess.run([str(engine), "--convert", str(ck), str(mpw)], cwd=engine.parent,
                   check=True, capture_output=True, timeout=120)
    ev = evaluate.evaluate_one(evaluate.EVALUATOR, "metalpuffer", checkpoint, {}, FINAL)
    return {**record, "eval": ev, "eval_score": evaluate.score(ev),
            "eval_median": ev.get("score_median"), "eval_sd": ev.get("score_sd"),
            "eval_episodes": ev.get("episodes", 0), "checkpoint_sha256": evaluate.sha256_file(ck),
            "mpw_sha256": evaluate.sha256_file(mpw)}


def load_arm(arm: str) -> dict:
    p = RESULTS_DIR / f"{arm}.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"row": arm, "flags": [], "runs": []}


def save_arm(data: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    arm = data["row"]
    data["runs"] = sorted(data["runs"], key=lambda r: r["seed"])
    temp = RESULTS_DIR / f"{arm}.json.tmp"
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(RESULTS_DIR / f"{arm}.json")
    if data["runs"]:
        keys = list(dict.fromkeys(k for r in data["runs"] for k, v in r.items() if not isinstance(v, (dict, list))))
        with (RESULTS_DIR / f"{arm}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            for r in data["runs"]:
                w.writerow(r)


def build_flag_list(extra_flags: list[str], full_override: bool) -> list[str]:
    if full_override:
        return list(extra_flags)
    flags = list(BASE_ENV_ARGS)
    for key, value in (("--arch", "mingru"), ("--hidden", "32"), ("--layers", "4")):
        if key not in extra_flags:
            flags.extend([key, value])
    # Replace scalar defaults in place instead of relying on parser precedence.
    extra = list(extra_flags)
    for key in tuple(extra):
        if key.startswith("--") and key in flags:
            dst = flags.index(key)
            src = extra.index(key)
            if dst + 1 < len(flags) and not flags[dst + 1].startswith("--"):
                if src + 1 >= len(extra) or extra[src + 1].startswith("--"):
                    raise ValueError(f"missing value for {key}")
                flags[dst + 1] = extra.pop(src + 1)
            extra.pop(src)
    return flags + extra


def run_single(engine: Path, arm: str, flags: list[str], seed: int, save_ckpt: bool,
               env_overrides: dict[str, str]) -> dict:
    run_dir = RUNS_DIR / arm / f"s{seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    log = run_dir / "train.jsonl"
    cmd = ["caffeinate", "-ims", "/usr/bin/time", "-l", str(engine), *flags,
           "--seed", str(seed), "--no-tui", "--log", str(log)]
    if save_ckpt:
        cmd += ["--save", str(run_dir / "ck")]

    run_env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    run_env.update(env_overrides)

    swap_mb = swap_used_mb()
    therm = thermal_state()
    t0_wall = time.time()
    t0_awake = time.clock_gettime(time.CLOCK_UPTIME_RAW)
    try:
        done = subprocess.run(cmd, cwd=engine.parent, env=run_env, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired as exc:
        (run_dir / "stdout.log").write_bytes(exc.stdout or b"")
        (run_dir / "stderr.log").write_bytes(exc.stderr or b"")
        return {"seed": seed, "exit_code": 124, "error": "training timed out after 600s", "saved": False}
    cold_wall_s = time.time() - t0_wall
    awake_s = time.clock_gettime(time.CLOCK_UPTIME_RAW) - t0_awake
    asleep_s = round(cold_wall_s - awake_s, 2) if (cold_wall_s - awake_s) >= 1.0 else 0.0

    (run_dir / "stdout.log").write_text(done.stdout)
    (run_dir / "stderr.log").write_text(done.stderr)

    rec = {
        "seed": seed, "exit_code": done.returncode,
        "cold_wall_s": round(cold_wall_s, 4), "asleep_s": asleep_s,
        "swap_used_mb": swap_mb, "thermal": therm,
        "saved": save_ckpt and (run_dir / "ck").is_file(),
        **parse_time_l(done.stderr),
    }
    return attach_training(rec, log, done.stdout)


def attach_training(rec: dict, log: Path, stdout: str) -> dict:
    """Preserve partial training measurements on failure without scoring the failed checkpoint."""
    if not log.exists():
        return {**rec, "error": "training produced no log"}
    if "GPU: Apple M4 |" not in stdout or "Env 'puffer_breakout'" not in stdout:
        return {**rec, "error": "unexpected hardware or environment"}
    metadata = [line for line in stdout.splitlines()
                if line.startswith(("[metalpuffer] Hardware:", "[metalpuffer] Env ", "[metalpuffer] CPU",
                                    "[metalpuffer] Rollout autotune:"))]
    try:
        metrics = parse_train_jsonl(log, stdout)
    except (ValueError, RuntimeError, TypeError, KeyError) as exc:
        return {**rec, "error": f"invalid training log ({type(exc).__name__})"}
    record = {**rec, **metrics, "dispatch": metadata}
    if metrics["nonfinite"]:
        record["error"] = "nonfinite training metrics"
    elif rec["exit_code"]:
        record["error"] = "training failed"
    return record


def reached(r: dict) -> bool:
    return (not r.get("error") and r.get("exit_code") == 0 and r.get("nonfinite") is False
            and r.get("stalled") is False and r.get("reached_700") is True and r.get("train_700_s") is not None)


def summarize_arm(data: dict) -> dict:
    """Keep failures in the denominator. Never report a winners-only time as the arm's median."""
    runs = data["runs"]
    hits = [r for r in runs if reached(r)]
    times = [r["train_700_s"] for r in hits]
    complete = len(hits) == len(runs) and bool(runs)
    timing = complete and not any(r.get("asleep_s") for r in runs)

    def aggregate(key, operation=statistics.median):
        vals = [r.get(key) for r in runs]
        return operation(vals) if vals and all(v is not None and math.isfinite(v) for v in vals) else None

    return {
        "row": data["row"], "n": len(runs), "reached_700_count": len(hits),
        "median_sps": aggregate("sps"), "median_warm_sps": aggregate("warm_sps"),
        "max_peak_sps": aggregate("peak_sps", max),
        "median_steps_700": aggregate("train_700_steps") if complete else None,
        "median_t700_s": statistics.median(times) if timing else None,
        "mean_t700_s": statistics.fmean(times) if timing else None,
        "p90_t700_s": percentile(times, 0.90) if timing else None,
        "best_t700_s": min(times) if times else None,
        "hit_median_s": statistics.median(times) if times else None,
        "median_warm_t700_s": aggregate("train_700_warm_s") if timing else None,
        "median_cold_wall_s": aggregate("cold_wall_s"),
        "median_engine_s": aggregate("engine_wall_s"),
        "median_warmup_s": aggregate("warmup_iter1_s"),
        "mean_train_return": aggregate("train_return", statistics.fmean),
        "mean_eval_score": aggregate("eval_score", statistics.fmean),
        "rollout_ms": aggregate("rollout_ms_mean"), "gae_ms": aggregate("gae_ms_mean"),
        "train_ms": aggregate("train_ms_mean"), "sync_ms": aggregate("sync_ms_mean"),
        "peak_rss_mb": aggregate("peak_rss_mb"),
    }


def print_summary(arm_names: list[str]) -> None:
    print(f"{'Arm':29} {'Hits':>6} {'SPS (M)':>9} {'Steps (M)':>10} {'Median s':>10} "
          f"{'P90 s':>8} {'Hit-only s':>11} {'Eval':>8}")
    for name in arm_names:
        s = summarize_arm(load_arm(name))
        values = []
        for key, scale, digits in [("median_sps", 1e6, 2), ("median_steps_700", 1e6, 2),
                                   ("median_t700_s", 1, 3), ("p90_t700_s", 1, 3),
                                   ("hit_median_s", 1, 3), ("mean_eval_score", 1, 1)]:
            values.append(f"{s[key] / scale:.{digits}f}" if s[key] is not None else "-")
        counts = f"{s['reached_700_count']}/{s['n']}"
        print(f"{name:29} {counts:>6} " + " ".join(v.rjust(w) for v, w in zip(values, [9, 10, 10, 8, 11, 8])))


def run_plan(spec: dict, seeds: list[int]) -> tuple[dict, list]:
    arms = {a["name"]: {**a, "revision": a.get("revision", spec.get("revision")),
                        "flags": build_flag_list(a["flags"], a.get("full_override", False))}
            for a in spec["arms"]}
    plan = [(seed, name) for seed, row in zip(seeds, orders(spec, seeds)) for name in row]
    for a in arms.values():
        if a.get("loop_gate_init") is not None:
            flags = a["flags"]
            if ("--arch" not in flags or flags[flags.index("--arch") + 1] != "mlp" or
                    "--loop-depth" not in flags or int(flags[flags.index("--loop-depth") + 1]) <= 1):
                raise ValueError("gate initialization requires a looped MLP")
    return arms, plan


def cmd_interleaved(args: argparse.Namespace) -> int:
    global RUNS_DIR, RESULTS_DIR
    spec = json.loads(Path(args.spec).read_text())
    seeds = parse_seeds(args.seeds or spec["seeds"])
    arms, plan = run_plan(spec, seeds)
    score = args.eval or spec.get("evaluate", False)
    save = args.save or score
    # Main saves all loop parameters in checkpoint v10, but its v5 inference exporter drops them.
    # A common exporter can read the original checkpoints after timed training has finished.
    exporter = spec.get("export_revision")
    if args.dry_run:
        if exporter:
            print(f"Shared checkpoint exporter @ {exporter}")
        for name, a in arms.items():
            edit = f" with loop gate {a['loop_gate_init']}" if "loop_gate_init" in a else ""
            print(f"{name} @ {a['revision']}{edit}: ./metalpuffer " + " ".join(a["flags"]))
        for seed, row in zip(seeds, orders(spec, seeds)):
            print(f"{seed}: " + " ".join(row))
        print(f"{len(plan)} timed runs, {len(seeds)*FINAL['envs'] if score else 0} evaluation episodes per arm")
        return 0
    if args.output:
        root = Path(args.output).resolve()
        RESULTS_DIR, RUNS_DIR = root / "results", root / "runs"
    for name in arms:
        if (RESULTS_DIR / f"{name}.json").exists() or (RUNS_DIR / name).exists():
            raise SystemExit(f"{name} already has records. Use --output with a new directory to replay.")
    with tempfile.TemporaryDirectory(prefix="looped_m4_") as tmp:
        builds = {}
        keys = {name: (a["revision"], a.get("loop_gate_init")) for name, a in arms.items()}
        build_keys = list(keys.values())
        if score and exporter:
            build_keys.append((exporter, None))
        for key in dict.fromkeys(build_keys):
            engine = build_snapshot(Path(tmp), *key)
            subprocess.run([str(engine), "--compile-shaders"], cwd=engine.parent, check=True)
            builds[key] = (engine, evaluate.sha256_file(engine)[:16])
        if score:
            subprocess.run(["make", "-C", "bench/cross-platform", "eval"], cwd=REPO, check=True)
            subprocess.run([str(evaluate.EVALUATOR), "--self-test"], cwd=REPO, check=True)
        data = {name: {"row": name, "flags": a["flags"], "env": a.get("env", {}), "runs": []}
                for name, a in arms.items()}
        for order, (seed, name) in enumerate(plan):
            a = arms[name]
            engine, digest = builds[keys[name]]
            r = run_single(engine, name, a["flags"], seed, save, data[name]["env"])
            modified = a.get("loop_gate_init") is not None
            r.update(commit=a["revision"], binary_sha16=digest, dirty=modified, order=order)
            if modified:
                r.update(loop_gate_init=a["loop_gate_init"],
                         network_sha256=evaluate.sha256_file(engine.parent / "src/network.mm"))
            data[name]["runs"].append(r)
            save_arm(data[name])
            print(f"{order + 1}/{len(plan)} {name} s{seed} T700={r.get('train_700_s')} "
                  f"return={r.get('train_return')} {r.get('error', '')}", flush=True)

        # Time all training before starting CPU scoring. Persist before optional checkpoint removal.
        if score:
            todo = [(name, r) for name, d in data.items() for r in d["runs"] if r["saved"] and not r.get("error")]

            def score_one(item):
                name, r = item
                engine, digest = builds[(exporter, None) if exporter else keys[name]]
                if exporter:
                    r = dict(r, export_revision=exporter, export_sha16=digest)
                ck = RUNS_DIR / name / f"s{r['seed']}" / "ck"
                return name, ck, score_run(engine, ck, r)

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for name, ck, scored in pool.map(score_one, todo):
                    d = data[name]
                    d["runs"] = [scored if r["seed"] == scored["seed"] else r for r in d["runs"]]
                    save_arm(d)
                    if args.prune_ckpts and scored["eval_score"] is not None:
                        ck.unlink()
                        ck.with_suffix(".mpw").unlink()
    print_summary(list(arms))
    return int(any(r.get("error") or r.get("nonfinite") or (score and r.get("eval_score") is None)
                   for d in data.values() for r in d["runs"]))


def cmd_summary(args: argparse.Namespace) -> int:
    names = args.arms if args.arms else [p.stem for p in sorted(RESULTS_DIR.glob("*.json"))]
    print_summary(names)
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    """Run short diagnostic passes separately from any timed training or score comparison."""
    destination = args.output.resolve()
    if not args.dry_run:
        destination.mkdir(exist_ok=False, parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    env["MP_PROFILE_KERNELS"] = "1"
    names = ["main_d1", "main_d2", "main_d4", "c12_mingru_base", "c12_mingru_M4"]
    if args.selected:
        names = [json.loads((HERE / "specs/final.json").read_text())["selected_arm"]]
    for name in names:
        flags = load_arm(name)["flags"].copy()
        batch = int(flags[flags.index("--num-envs") + 1]) * int(flags[flags.index("--bptt") + 1])
        flags[flags.index("--total-steps") + 1] = str(32 * batch)
        cmd = ["./metalpuffer", *flags, "--seed", "301", "--no-tui"]
        print("MP_PROFILE_KERNELS=1", shlex.join(cmd), flush=True)
        if args.dry_run:
            continue
        target = destination / f"{name}.txt"
        with target.open("x") as log:
            done = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
        out = target.read_text()
        done.check_returncode()
        if ("GPU: Apple M4 |" not in out or "Env 'puffer_breakout'" not in out or "NaNs=NO" not in out
                or "GPU time per iteration over 29 iterations" not in out or "[profile] dropped:" in out
                or "[profile] host encode + submit" not in out):
            raise SystemExit(f"{target}: incomplete or invalid GPU profile")
        if "--loop-depth" in flags:
            depth = flags[flags.index("--loop-depth") + 1]
            expected = f"dispatch flash_ppo_train_h64_k128_1tg_f16 depth={depth} obs_pad=120 threads=256 "
            if expected not in out or not re.search(r"\[profile\]\s+flash_ppo\s+[\d.]+ ms/iter", out):
                raise SystemExit(f"{target}: expected the pinned K<=128 FlashPPO kernel at depth {depth}")
        else:
            layers = flags[flags.index("--layers") + 1]
            if f"arch=mingru(L={layers},H=32)" not in out or "CPU+SME2 share:" not in out or "bwd_fused" not in out:
                raise SystemExit(f"{target}: expected a fused MinGRU profile with CPU sharing")
        for line in out.splitlines():
            if line.startswith("[profile]"):
                print(line)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base = load_arm(args.base)
    opt = load_arm(args.option)
    if sorted(r["seed"] for r in base["runs"]) != sorted(r["seed"] for r in opt["runs"]):
        raise SystemExit("Cannot compare unequal seed sets")
    res = paired.paired_comparison(base, opt, args.metric)
    t, (lo, hi) = res["t"], res["bootstrap_ci"]
    print(f"Paired comparison ({args.metric}, {res['n']} seeds {res['seeds'][0]}..{res['seeds'][-1]}): {args.option} - {args.base}")
    print(f"  means: {res['base_mean']:.4f} -> {res['option_mean']:.4f} (diff {res['mean_diff']:+.4f})")
    print(f"  sign-flip p = {res['signflip_p']:.4g}")
    print(f"  paired t 95% CI: [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] (t={t['t']:.2f}, p={t['p']:.4g})")
    print(f"  bootstrap 95% CI: [{lo:+.4f}, {hi:+.4f}]")
    if args.metric == "eval_score":
        kept, why = paired.learning_kept(res)
        margin_2pct = -0.02 * res["base_mean"]
        ni_pass = lo >= margin_2pct
        print(f"  LEARNING CHECK (p > 0.1 or higher): {'PASS' if kept else 'FAIL'} ({why})")
        print(f"  2% NON-INFERIORITY (95% CI lo {lo:+.2f} >= {margin_2pct:+.2f}): {'PASS' if ni_pass else 'FAIL'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--spec", required=True)
    p_run.add_argument("--seeds", help="defaults to the seeds recorded in the spec")
    p_run.add_argument("--output", help="fresh destination for runs/ and results/ when replaying")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--save", action="store_true")
    p_run.add_argument("--eval", action="store_true")
    p_run.add_argument("--prune-ckpts", action="store_true")
    p_run.add_argument("--workers", type=int, default=8)
    p_run.set_defaults(func=cmd_interleaved)

    profile = sub.add_parser("profile", help="profile the current build and check FlashPPO dispatch")
    profile.add_argument("--output", type=Path, required=True, help="new directory for GPU timestamps")
    profile.add_argument("--selected", action="store_true", help="profile only the selected final architecture")
    profile.add_argument("--dry-run", action="store_true")
    profile.set_defaults(func=cmd_profile)

    p_sum = sub.add_parser("summary")
    p_sum.add_argument("arms", nargs="*")
    p_sum.set_defaults(func=cmd_summary)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--base", required=True)
    p_cmp.add_argument("--option", required=True)
    p_cmp.add_argument("--metric", default="eval_score")
    p_cmp.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
