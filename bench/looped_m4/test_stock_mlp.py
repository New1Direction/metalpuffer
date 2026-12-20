#!/usr/bin/env python3
"""Check the stock main MLP command against the architecture-aware preset, on Metal."""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import run_bench as bench
from verify_t700 import MAIN, require


def main():
    spec = json.loads((bench.HERE / "specs/phase1_baseline.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    with tempfile.TemporaryDirectory(prefix="stock_mlp_") as tmp:
        root = Path(tmp)
        stock = bench.build_snapshot(root, MAIN)
        fixed = bench.build_snapshot(root, spec["revision"])
        print("MLP, one block, width 64, two minibatches, seed 700, 8 iterations of 131,072 steps")
        print(f"main {MAIN} --fused-env-rollout")
        print(f"preset {spec['revision']} --m4-maxout")
        for depth in (1, 2, 4):
            flags = bench.load_arm(f"main_d{depth}")["flags"].copy()
            flags[flags.index("--total-steps") + 1] = str(8 * 4096 * 32)
            flags += ["--seed", "700", "--no-tui"]
            # Main's literal preset requests unsupported MinGRU-only kernels.
            bad = subprocess.run([stock, *flags], cwd=stock.parent, env=env, capture_output=True,
                                 text=True, timeout=120)
            note = "--fused-rollout is written for the MinGRU network"
            require(bad.returncode == 1 and note in bad.stderr and "steps=0 " in bad.stdout,
                    f"depth {depth}: unexpected preset behavior")
            print(f"depth {depth}, stock preset rejected before training, exit {bad.returncode}")
            digest = []
            for engine, tag in ((fixed, "preset"), (stock, "main")):
                if engine == stock:
                    flags[flags.index("--m4-maxout")] = "--fused-env-rollout"
                ck = root / f"{tag}_d{depth}"
                run = subprocess.run([engine, *flags, "--save", ck], cwd=engine.parent, env=env,
                                     capture_output=True, text=True, check=True, timeout=120)
                expected = "arch=mlp(L=1,H=64)" if depth == 1 else f"arch=mlp(L=1,R={depth},H=64)"
                require(expected in run.stdout and "NaNs=NO" in run.stdout and "steps=1048576" in run.stdout,
                        f"{tag}, depth {depth}: unexpected training output")
                digest.append(bench.evaluate.sha256_file(ck))
            require(digest[0] == digest[1], f"depth {depth}: checkpoints differ")
            print(f"depth {depth}, identical checkpoints, SHA-256 {digest[0]}")


if __name__ == "__main__":
    main()
