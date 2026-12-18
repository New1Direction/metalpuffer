"""Exploratory pilot (development seeds only): MetalPuffer learning curves on the Breakout port, to set thresholds."""
from __future__ import annotations

import concurrent.futures as cf
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.home() / "metalpuffer"
OUT = Path(__file__).resolve().parent / "runs"
EVAL = REPO / "bench/cross-platform/build/breakout_eval"
INI = REPO / "bench/cross-platform/reference/pufferlib/config"
BASE = ["--env-metal", "examples/puffer_breakout.metal", "--no-tui"]
TRACK_A = ["--num-envs", "4096", "--bptt", "32", "--arch", "mingru", "--hidden", "32", "--layers", "4",
           "--minibatches", "2", "--epochs", "1", "--gamma", "0.96761483", "--gae-lambda", "0.982877254",
           "--clip-coef", "0.81228894", "--vf-coef", "3.46657705", "--ent-coef", "0.00489364704",
           "--max-grad-norm", "1.10759413"]
ARMS = {"mp_default": (["--total-steps", "55000000"], 16), "track_a": (TRACK_A + ["--total-steps", "54919168"], 8)}


def train(arm: str, seed: int) -> Path:
    args, every = ARMS[arm]
    d = OUT / f"{arm}_s{seed}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [str(REPO / "metalpuffer"), *BASE, *args, "--seed", str(seed), "--save", str(d / "ck"),
           "--save-every", str(every), "--log", str(d / "train.jsonl")]
    t0 = time.time()
    with open(d / "stdout.txt", "w") as f:
        rc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT).returncode
    (d / "launch.json").write_text(json.dumps({"launch_wall": t0, "exit_wall": time.time(), "rc": rc, "cmd": cmd}))
    return d


def evaluate(ckpt: Path, envs: int) -> dict:
    mpw = ckpt.with_suffix(ckpt.suffix + ".mpw")
    subprocess.run([str(REPO / "metalpuffer"), "--convert", str(ckpt), str(mpw)], cwd=REPO, check=True,
                   capture_output=True)
    out = subprocess.run([str(EVAL), "--policy", f"mpw:{mpw}", "--envs", str(envs), "--seed", "900001",
                          "--ini-dir", str(INI)], cwd=REPO, check=True, capture_output=True, text=True).stdout
    r = json.loads(out)
    r["checkpoint"] = ckpt.name
    r["mtime"] = ckpt.stat().st_mtime
    mpw.unlink()
    return r


def main() -> None:
    seeds = [int(s) for s in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 3]
    dirs = [train(arm, s) for s in seeds for arm in ARMS]
    with cf.ProcessPoolExecutor(max_workers=8) as ex:
        for d in dirs:
            ckpts = sorted(p for p in d.glob("ck.*") if not p.name.endswith(".mpw"))
            results = list(ex.map(evaluate, ckpts, [256] * len(ckpts)))
            (d / "evals.json").write_text(json.dumps(results, indent=1))
            print(d.name, [round(r["score_mean"], 1) for r in results], flush=True)


if __name__ == "__main__":
    main()
