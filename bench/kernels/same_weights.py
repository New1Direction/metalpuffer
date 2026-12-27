"""The default trainer optimizations must leave final weights unchanged, byte for byte.

    same_weights.py [folder of a build, default: this checkout]

Trains the built-in games on the CPU backend, which also covers the rollout for outside games, once with the defaults
and once with each switch turned back. Entity runs compare Muon implementations within one attention mode.
Packing and matrix attention can change rounding, so their weights need not match the default path.
Exits with 1 if a required comparison fails.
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


def weights(build, flags, settings, common=COMMON):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = pathlib.Path(folder) / "w.ckpt"
        done = subprocess.run(["./metalpuffer", *flags.split(), *common, "--save", str(checkpoint)], cwd=build,
                              env={**clean, **settings}, capture_output=True, text=True, check=False, timeout=180)
        log = done.stdout + done.stderr
        if (done.returncode != 0 or not checkpoint.is_file() or not checkpoint.stat().st_size
                or "NaNs=NO" not in log or "NaNs=YES" in log):
            raise SystemExit(f"run failed ({done.returncode}): {flags} {settings}\n{log[-800:]}")
        return checkpoint.read_bytes()


def compare(build, name, flags, switches, settings, common=COMMON):
    reference = weights(build, flags, settings, common)
    if weights(build, flags, settings, common) != reference:
        print(f"FAIL  {name}: two identical runs differ, so this case proves nothing")
        return False
    ok = True
    for switch, value in switches.items():
        same = weights(build, flags, {**settings, switch: value}, common) == reference
        ok = ok and same
        print(f"{'PASS' if same else 'FAIL'}  {name}: {switch}={value} "
              f"{'same weights' if same else 'DIFFERENT weights'} ({hashlib.sha256(reference).hexdigest()[:12]})")
    return ok


def entity_muon(build):
    # Group the 32 brick flags into 8 objects for a kernel correctness check.
    flags = "--env breakout --entity-obs 5,8,4 --arch mingru --hidden 128 --layers 2 --num-envs 128 --opt muon"
    common = "--backend cpu --bptt 16 --minibatches 4 --total-steps 32768 --seed 37 --no-tui".split()
    modes = [
        ("all slots", flags, {}),
        ("packed slots", flags, {"MP_ENT_LIVE": "1"}),
        ("row attention", flags + " --entity-self-attn", {}),
        ("matrix attention", flags + " --entity-self-attn", {"MP_SA_ROWS": "0"}),
    ]
    ok = True
    for name, args, settings in modes:
        ok &= compare(build, f"entity Muon, {name}", args, {"MP_MUON_SPLIT": "0"}, settings, common)
    return ok


def main(build):
    ok = True
    for name, flags in CASES.items():
        ok &= compare(build, name, flags, SWITCHES, {})
    ok &= entity_muon(build)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT))
