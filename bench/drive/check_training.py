"""Validate one native 'drive train' run, independently of its planning results."""
import argparse
import json
import math
from pathlib import Path
import sys


def check_log(path, iterations):
    required = set("iter steps ep_len ep_return failure_rate goal_rate hardness replay_rate "
                   "pg_loss vf_loss entropy kl clipfrac grad_norm lr".split())
    replay = gradient = False
    count = 0
    with path.open(encoding="utf-8") as stream:
        for count, line in enumerate(stream, 1):
            where = f"{path} line {count}"
            row = json.loads(line)
            if not isinstance(row, dict) or not required.issubset(row):
                raise ValueError(f"{where} missing Drive PPO metrics")
            for key, value in row.items():
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"{where} invalid {key}")
            # policy.mm uses 128 environments and an 8-step rollout. Every
            # decision ends an episode, and ppo.mm logs every iteration.
            if row["iter"] != count or row["steps"] != count * 128 * 8 or row["ep_len"] != 1:
                raise ValueError(f"{where} incorrect iteration, step count or episode length")
            for key in ("failure_rate", "goal_rate", "hardness", "clipfrac"):
                if not 0 <= row[key] <= 1:
                    raise ValueError(f"{where} invalid {key}")
            if row["failure_rate"] + row["goal_rate"] > 1 + 1e-6:
                raise ValueError(f"{where} goals and failures exceed the response count")
            if row["grad_norm"] < 0 or row["lr"] <= 0:
                raise ValueError(f"{where} invalid gradient norm or learning rate")
            # The 512-episode window spans four draws per environment.
            # A scheduled replay can instead draw fresh traffic if the queue is empty.
            if not 0 <= row["replay_rate"] <= .25:
                raise ValueError(f"{where} invalid replay rate")
            replay |= row["replay_rate"] > 0
            gradient |= row["grad_norm"] > 0
    if count != iterations:
        raise ValueError(f"{path} expected {iterations} iterations, got {count}")
    if not replay or not gradient:
        raise ValueError(f"{path} expected hard case replay and a nonzero gradient during training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--iterations", type=int, default=64)
    args = parser.parse_args()
    try:
        check_log(args.folder / "train.jsonl", args.iterations)
        for name in ("policy.ckpt", "policy.mpw"):
            path = args.folder / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or empty {path}")
    except (OSError, ValueError, OverflowError) as exc:
        sys.exit(f"FAIL  {exc}")
    print(f"PASS  {args.iterations} Drive PPO iterations, hard case replay and nonempty policy files")
