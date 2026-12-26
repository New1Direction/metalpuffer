"""The default trainer optimizations must leave final weights unchanged, byte for byte.

    same_weights.py [folder of a build, default: this checkout]

Trains the built-in games on the CPU backend, which also covers the rollout for outside games, once with the defaults
and once with each switch turned back. Takes about a minute. Exits with 1 if any checkpoint differs.
"""

import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMON = "--backend cpu --minibatches 4 --epochs 2 --bptt 32 --total-steps 1000000 --seed 5 --no-tui".split()
CASES = {
    "breakout, plain network": "--env breakout --arch mlp --hidden 64 --layers 1 --num-envs 1024",
    "squared, recurrent": "--env squared --arch mingru --hidden 128 --layers 2 --num-envs 1024",
    "snake, recurrent, Muon": "--env snake --arch mingru --hidden 128 --layers 4 --num-envs 512 --opt muon --lr 0.01 --muon-lr 0.01",
    "breakout, recurrent, overlapped": "--env breakout --arch mingru --hidden 128 --layers 1 --num-envs 1024 --async",
}
SWITCHES = {"MP_ROLLOUT_ONE_BUFFER": "1", "MP_FIXED_LOOPS": "0", "MP_MUON_SPLIT": "0"}


def weights(build, flags, settings):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = pathlib.Path(folder) / "w.ckpt"
        done = subprocess.run(["./metalpuffer", *flags.split(), *COMMON, "--save", str(checkpoint)], cwd=build,
                              env={**clean, **settings}, capture_output=True, text=True, check=False, timeout=180)
        if done.returncode != 0 or not checkpoint.is_file() or not checkpoint.stat().st_size:
            raise SystemExit(f"run failed ({done.returncode}): {flags} {settings}\n{(done.stdout + done.stderr)[-800:]}")
        return checkpoint.read_bytes()


def main(build):
    failed = False
    for name, flags in CASES.items():
        reference = weights(build, flags, {})
        if weights(build, flags, {}) != reference:
            print(f"FAIL  {name}: two identical runs differ, so this case proves nothing")
            failed = True
            continue
        for switch, value in SWITCHES.items():
            same = weights(build, flags, {switch: value}) == reference
            failed = failed or not same
            print(f"{'PASS' if same else 'FAIL'}  {name}: {switch}={value} {'same weights' if same else 'DIFFERENT weights'} ({hashlib.sha256(reference).hexdigest()[:12]})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT))
