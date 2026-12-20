#!/usr/bin/env python3
"""Exercise three-slot, one-iteration-lag FlashPPO at the Breakout loop depths on the M4."""
import os
import subprocess
import tempfile
from pathlib import Path

import run_bench as bench
from verify_t700 import require


def main():
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    with tempfile.TemporaryDirectory() as temp:
        for depth in (1, 2, 4):
            flags = bench.load_arm(f"c12_mlp_d{depth}_E1M4")["flags"].copy()
            # Recomputing GAE disables deferred CPU work on MLPs. Keep profiling off for zero-copy.
            flags.remove("--gae-recompute")
            flags[flags.index("--total-steps") + 1] = str(32 * 4096 * 32)
            log = Path(temp) / f"depth_{depth}.jsonl"
            run = subprocess.run(["./metalpuffer", *flags, "--seed", "700", "--no-tui", "--log", log],
                                 cwd=bench.REPO, capture_output=True, text=True, env=env, timeout=120, check=True)
            rec = bench.attach_training({"exit_code": run.returncode}, log, run.stdout)
            require(not rec.get("error") and rec["iters"] == 32 and "NaNs=NO" in run.stdout,
                    f"depth {depth}: incomplete or nonfinite training")
            arch = "arch=mlp(L=1,H=64)" if depth == 1 else f"arch=mlp(L=1,R={depth},H=64)"
            require(arch in run.stdout and "FlashPPO minibatch" in run.stdout and
                    "one iteration late" in run.stdout and "Rollout autotune: JIT megakernel" in run.stdout and
                    "using the generic pipeline" not in run.stderr, f"depth {depth}: missed deferred CPU or JIT path")
            print(f"Depth {depth} passed 32 iterations with deferred CPU training and both rollout paths")
            for line in rec["dispatch"]:
                print(line)


if __name__ == "__main__":
    main()
