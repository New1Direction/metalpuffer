"""Isolated child. Reuse the frozen run_one.run verbatim, including both monotonic endpoints.

No work is done on weights or games until the original parent invokes it.
All novel scoring paths still pass through evaluate.summarize/encode/sha.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys


def configure(reference, trainer, scorer, cfg):
    from .common import require
    from .recipes import recipe
    sys.path.insert(0,str(reference/"bench/learning"))
    import run_one
    import queue_eval
    import evaluate
    require(Path(run_one.__file__).resolve().is_relative_to(reference),"wrong launcher")
    require(Path(evaluate.__file__).resolve().is_relative_to(reference),"wrong evaluator")
    run_one.ROOT = trainer
    command = run_one.command
    choose = queue_eval.select

    def configure_command(name, seed, folder):
        args,runtime,_ = command(name,seed,folder)
        return recipe(args,runtime,cfg)

    def packed(spec, seed, n, hidden, layers, tmp):
        require((n,hidden,layers)==(1024,32,1),"wrong evaluation task")
        out = subprocess.run([scorer,spec,str(seed),str(cfg["workers"])],cwd=reference,
                             stdout=subprocess.PIPE,timeout=120,check=True).stdout
        row = struct.Struct("<5i")
        require(len(out)==n*row.size,"incomplete scorer")
        return [(i,0,score,frames,steps,z) for i,score,frames,steps,z in row.iter_unpack(out)]

    def select(workers, dynamic):
        require(dynamic and workers==10,"unexpected launcher change")
        choose(cfg["workers"],True)

    run_one.command = configure_command
    run_one.ROLLOUTS["gpu-short"]=cfg["rollouts"]
    if cfg["scorer"]=="packed":
        require(scorer and scorer.is_file(),"no packed scorer")
        queue_eval.scheduled = packed
    run_one.select = select
    return run_one,evaluate


def child():
    from .common import read, require
    p = argparse.ArgumentParser()
    p.add_argument("spec",type=Path)
    a = p.parse_args()
    spec = read(a.spec)
    data = Path(spec["folder"]).resolve()
    require(not data.exists(),"stale launch")
    ref = Path(spec["reference"]).resolve()
    trainer = Path(spec["trainer"]).resolve()
    scorer = Path(spec["scorer_path"]).resolve() if spec.get("scorer_path") else None
    run_one,evaluate = configure(ref,trainer,scorer,spec["config"])
    seed = spec["seed"]
    if "archived_policy" in spec:
        run_one.select(10,True)
        result = evaluate.score("mpw:"+spec["archived_policy"],seed+7000000,1024,
                                layers=1,hidden=32,output=data)
        print(json.dumps(result,allow_nan=False))
        return
    run_one.run(seed,data,name="gpu-short")


if __name__ == "__main__":
    child()
