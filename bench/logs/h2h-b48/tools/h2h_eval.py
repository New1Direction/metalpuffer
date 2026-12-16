#!/usr/bin/env python3
"""Run head-to-head evals of saved duel-arena checkpoints and append one CSV row per eval.

Usage: h2h_eval.py JOBS.tsv OUT.csv [WORKERS]
JOBS.tsv: one job per line, tab-separated: tag, x, y, eval_seed, mode (stoch | det). Checkpoint x sits in seat 0.
Jobs already in OUT.csv are skipped, so an interrupted run can be restarted. An eval's actions and env starts come
from its seed, but it keeps the first EPISODES games the GPU's episode ring reports, and which games of the last
32-step chunk those are depends on the order of the GPU's atomics. A replay can therefore differ by 0.001 in a
3-decimal field (15 of 96 evals did between sequential and 3-worker runs, a few between two sequential runs).
The study ran every job sequentially (WORKERS = 1).
"""
import csv
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

H2H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFEREE = os.environ.get("H2H_REFEREE", os.path.abspath(os.path.join(H2H, "..", "..", "..")))
ENV_FILE = os.path.join(H2H, "tools", "gpu_duel_arena_eval.metal")
CKPT_DIR = os.environ.get("H2H_CHECKPOINTS", os.path.join(H2H, "ckpt"))
NUM_ENVS = 4096          # 2048 arenas
EPISODES = 81920         # 40 games per arena
TIMEOUT_S = 120
FIELDS = ["tag", "x", "y", "eval_seed", "mode", "episodes", "score", "ko_rate", "seat0_win", "seat0_loss",
          "mean_len", "mean_return"]
HEAD_RE = re.compile(r"Eval duel_arena \(gpu, (deterministic|stochastic), fp16 vs opponent-ckpt, diff=[\d.]+\): "
                     r"(\d+) episodes")
BODY_RE = re.compile(r"return = (-?[\d.]+) \+/- [\d.]+ .*mean_len = ([\d.]+)\s+\|\s+win_rate=([\d.]+)\s+\|\s+"
                     r"ko_rate=([\d.]+)\s+\|\s+seat0_win=([\d.]+)\s+\|\s+seat0_loss=([\d.]+)")
ROUNDING = 0.0016        # the trainer prints 3 decimals


def key(row) -> tuple:
    return (row["tag"], row["x"], row["y"], str(row["eval_seed"]), row["mode"])


def run_job(job: tuple) -> dict:
    tag, x, y, seed, mode = job
    cmd = ["./metalpuffer", "--env-metal", ENV_FILE, "--eval", os.path.join(CKPT_DIR, f"{x}.ckpt"),
           "--eval-opp", os.path.join(CKPT_DIR, f"{y}.ckpt"), "--num-envs", str(NUM_ENVS),
           "--episodes", str(EPISODES), "--seed", str(seed),
           "--stochastic" if mode == "stoch" else "--deterministic", "--no-tui"]
    proc = subprocess.run(cmd, cwd=REFEREE, capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"{job}: exit {proc.returncode}: {out[-500:]}")
    head = HEAD_RE.search(out)
    body = BODY_RE.search(out)
    if head is None or body is None:
        raise RuntimeError(f"{job}: unparsed output: {out[-500:]}")
    want_mode = "stochastic" if mode == "stoch" else "deterministic"
    if head.group(1) != want_mode or int(head.group(2)) != EPISODES:
        raise RuntimeError(f"{job}: got mode {head.group(1)}, {head.group(2)} episodes")
    ret, mlen, score, ko, w, l = (float(v) for v in body.groups())
    if w + l > 1.0 + ROUNDING or abs(score - (w + 0.5 * (1.0 - w - l))) > ROUNDING:
        raise RuntimeError(f"{job}: inconsistent metrics score={score} win={w} loss={l}")
    return {"tag": tag, "x": x, "y": y, "eval_seed": seed, "mode": mode, "episodes": EPISODES, "score": score,
            "ko_rate": ko, "seat0_win": w, "seat0_loss": l, "mean_len": mlen, "mean_return": ret}


def main() -> int:
    jobs_path, out_path = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with open(jobs_path) as f:
        jobs = [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            done = {key(r) for r in csv.DictReader(f)}
    todo = [j for j in jobs if (j[0], j[1], j[2], j[3], j[4]) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    new_file = not os.path.exists(out_path)
    lock = threading.Lock()
    failures = 0
    with open(out_path, "a", newline="") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        futures = {pool.submit(run_job, j): j for j in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
            except Exception as exc:  # report and keep going; a rerun retries the failed job
                failures += 1
                print(f"FAILED {exc}", file=sys.stderr, flush=True)
                continue
            with lock:
                writer.writerow(row)
                f.flush()
            if n % 500 == 0:
                print(f"{n}/{len(todo)} done", flush=True)
    print(f"finished: {len(todo) - failures} ok, {failures} failed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
