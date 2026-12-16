"""Repeat the 48-seed study with two prebuilt trainers and a fresh output directory."""
import argparse
import os
import subprocess
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
ROOT = STUDY.parents[2]
OPTIONS = {
    "A0": "",
    "F": ";MP_CPU_LAG=1",
    "FL": ";MP_CPU_LAG=0",
    "FS": ";MP_CPU_SHARE=0",
    "FC": ";MP_CPU_SHARE=0.62;MP_CPU_LAG=0",
}


def run(baseline: Path, out: Path) -> None:
    for build in (baseline, ROOT):
        if ";" in str(build) or not os.access(build / "metalpuffer", os.X_OK):
            raise SystemExit(f"Expected a built trainer in a directory without semicolons at {build}")
    # bench.sh splits ARGS on spaces, uses + for a space and ; between options.
    if any(c.isspace() or c in "+;*?[" for c in str(out)):
        raise SystemExit("Use a simple output path without spaces, +, semicolons or glob characters.")
    ckpt = out / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")}
    runs = (STUDY / "training_order.txt").read_text().split()
    for folder, names in (("train", runs), ("train_fc", [f"FC_s{s}" for s in range(1000, 1048)])):
        specs = []
        for name in names:
            label, seed = name.split("_s")
            build = baseline if label == "A0" else ROOT
            specs.append(f"{name}={build}{OPTIONS[label]};ARGS=--seed+{seed}+--save+{ckpt / name}.ckpt")
        subprocess.run([str(ROOT / "bench/bench.sh"), "-n", "1", "-r", "5", "-c", "B",
                        "-o", str(out / folder), *specs], env=env, cwd=ROOT, check=True)
        for name in names:
            log = (out / folder / f"{name}_B_1.out").read_text()
            if "NaNs=NO" not in log or not (ckpt / f"{name}.ckpt").is_file():
                raise SystemExit(f"Check the log for {name} before running evaluations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="directory of a built cb1ab54 checkout")
    parser.add_argument("out", type=Path, help="new directory for training logs and checkpoints")
    args = parser.parse_args()
    run(args.baseline.resolve(), args.out.resolve())
