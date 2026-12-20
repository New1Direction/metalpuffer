#!/usr/bin/env python3
"""Replay the two former evaluator checks. These policies are historical controls only."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
from common import BUILD, RAW, ROOT, XP, dump, read, require, sha
from overlay import PLUGIN
from machine import environment_gate
from train import clean

PRIOR = XP / "results/evaluator_check/native-20261216T174531Z-e526a24"


def run(folder, out):
    gate = environment_gate("metal", folder)
    out.mkdir(parents=True, exist_ok=False)
    for item in sorted(read(PRIOR / "report.json")["checks"], key=lambda x: x["run"]):
        stem = item["run"] + "-" + Path(item["checkpoint"]).name
        file = RAW / "fixtures" / (stem + ".gz")
        original = PRIOR / (stem + ".episodes.csv")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            weights = work / "historical.ck"
            weights.write_bytes(gzip.decompress(file.read_bytes()))
            require(sha(weights) == item["sha256"], "different historical weights")
            policy = work / "policy.mpw"
            subprocess.run(
                [ROOT / "metalpuffer", "--convert", weights, policy],
                cwd=ROOT,
                check=True,
                timeout=90,
                capture_output=True,
            )
            print(stem, sha(weights), "starting paired replay", flush=True)
            args = [
                BUILD / "port",
                "--mode",
                "native",
                "--plugin",
                PLUGIN,
                "--obs",
                "fp16",
                "--eval-policy",
                "mpw:" + str(policy),
                "--envs",
                "4096",
                "--seed",
                "900003",
                "--max-steps",
                "36000",
                "--episodes-csv",
                work / "games.csv",
            ]
            env = dict(os.environ, H2H_LIBM=str(BUILD / "libm.bin"))
            result = json.loads(
                subprocess.check_output(
                    args, cwd=ROOT, env=env, text=True, timeout=7200
                )
            )
            result["result"]["eval_policy"] = "mpw:" + stem
            with original.open() as f, (work / "games.csv").open() as g:
                old = list(csv.DictReader(f))
                new = list(csv.DictReader(g))
            require(len(old) == len(new) == 4096, "missing games")
            historical = sum(
                any(
                    a[k] != b[k]
                    for k in (
                        "env",
                        "reference_score",
                        "reference_steps",
                        "reference_truncated",
                    )
                )
                for a, b in zip(old, new, strict=True)
            )
            discordant = sum(
                any(
                    b["reference_" + k] != b["native_" + k]
                    for k in ("score", "steps", "truncated")
                )
                for b in new
            )
            csv_gz = out / (stem + ".episodes.csv.gz")
            csv_gz.write_bytes(
                gzip.compress((work / "games.csv").read_bytes(), mtime=0)
            )
            data = {
                "historical_control_only": True,
                "checkpoint": sha(weights),
                "export": sha(policy),
                "command": [clean(str(x), work) for x in args],
                "gate": gate,
                "report": result,
                "historical_csv": sha(original),
                "paired_csv": sha(csv_gz),
                "old_reference_changed": historical,
                "new_pairs_different": discordant,
            }
            dump(out / (stem + ".json"), data)
            print(
                stem,
                "old reference changes",
                historical,
                "paired differences",
                discordant,
                result["result"]["paired"],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("metal", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    run(a.metal.resolve(), a.out.resolve())
