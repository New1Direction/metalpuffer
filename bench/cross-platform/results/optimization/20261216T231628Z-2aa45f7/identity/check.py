"""The measured binary's default path against the frozen binary: each arm's first-seed command, shortened.

Both binaries run each arm's confirmatory command for its first seed, cut to a few rollouts, with `--save` and without
MP_MPS_GEMM. The saved weights' SHA-256 must be equal. Run from the repository root of bench/metal-opt, after `make`,
with a checkout of bench/pufferlib-parity whose built binary is the frozen one (SHA-256 52a5e2d0...f934):

    python3 bench/cross-platform/results/optimization/20261216T231628Z-2aa45f7/identity/check.py <frozen checkout> <scratch dir>
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(BENCH))
from optimization import phases  # noqa: E402
from optimization.run_profile import TUNED_PATH  # noqa: E402
from runner import jobs  # noqa: E402

ARMS = (("track_a", 20), ("defaults", 12), ("tuned", 2))  # rollouts per shortened run


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_head(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    roots = {"frozen": Path(sys.argv[1]).resolve(), "measured": BENCH.parents[1]}
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    for name, root in roots.items():
        print(f"{name}: commit {git_head(root)}, binary {sha256(root / 'metalpuffer')}")
    tracks, tuned = jobs.load_tracks(), json.loads(TUNED_PATH.read_text())
    same = True
    for kind, rollouts in ARMS:
        digests = {}
        for name, root in roots.items():
            save = out / f"{kind}-{name}.ck"
            cmd = phases.profile_command(tracks, tuned, kind, "./metalpuffer", out / f"{kind}-{name}", rollouts)
            run = subprocess.run([*cmd, "--save", str(save)], cwd=root, env=env, capture_output=True, text=True,
                                 timeout=900)
            if run.returncode != 0:
                raise SystemExit(f"{kind} on the {name} binary exited {run.returncode}")
            digests[name] = sha256(save)
        equal = digests["frozen"] == digests["measured"]
        same = same and equal
        print(f"{kind}, {rollouts} rollouts: {'identical' if equal else 'DIFFERENT'} weights, "
              f"SHA-256 {digests['measured']}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
