"""Test packed NAVIX outputs against complete, unmodified upstream logs."""
import argparse
import gc
import json
from pathlib import Path
import resource
import sys
import time
import traceback
from types import SimpleNamespace

import jax
import numpy as np

from xla_memory import bytes_for, setup
from agents import check_pin
from bridge import NAMES, PIN, digest
from worker import extract, require


def describe(x):
    a = np.asarray(x)
    require(np.isfinite(a).all(),"nonfinite state or log")
    return dict(shape=list(a.shape),dtype=str(a.dtype),sha256=digest(a))


def measure(task,n,seed,budget,packed):
    agent,keys = setup(task,n,seed,budget,packed)
    compiled = jax.jit(jax.vmap(agent.train)).lower(keys).compile()
    mem = bytes_for(compiled)
    require(0 < mem["compiler_bytes"] <= 4_000_000_000,"memory plan")
    state,logs = jax.block_until_ready(compiled(keys))
    args = SimpleNamespace(mode="matched",learners=n,seed=seed,budget=budget,objects=True,packed=packed)
    payload,summary = extract(agent,args,state,logs)
    return dict(memory=mem,summary=summary,packed=packed,
                payload={name:describe(x) for name,x in payload.items()},
                state=[describe(x) for x in jax.tree.leaves(state)],
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*
                (1 if sys.platform=="darwin" else 1024))


def fixture(task,n,budget):
    seed = 8_300_001+10_000*task+(1_000 if n>16 else 0)
    return dict(task=task,n=n,seed=seed,budget=budget)


def design():
    for n,budget in ((16,32_000),(512,8_000)):
        for task in NAMES:
            yield fixture(task,n,budget)


def check(spec,d):
    require(spec==d["spec"] and d["pin"]==PIN,"qualification design changed")
    x,y = d["ordinary"],d["packed"]
    require(x["packed"] is False and y["packed"] is True,"log mode")
    for k in ("summary","state","payload"):
        require(x[k]==y[k],(k,"log wrapper changed output",spec))
    for r in (x,y):
        require(0 < r["peak_rss"] < 8_000_000_000,"qualification memory")
        require(0 < r["memory"]["compiler_bytes"] <= 4_000_000_000,"planned memory")
        require(r["summary"]["steps"]==spec["n"]*spec["budget"],"decision count")
        require(len(r["state"])>5 and {"weights","done_bits","completed","return_sum"}
                <= set(r["payload"]),"incomplete state or log")
        require(r["payload"]["weights"]["sha256"]==r["summary"]["parameter_sha256"][0],"weights")


def run(file):
    pin = check_pin()
    with file.open("x") as out:
        for i,spec in enumerate(design()):
            item = dict(spec=spec,pin=pin,jax=jax.__version__,platform=jax.default_backend())
            try:
                for packed in ([False,True] if i%2==0 else [True,False]):
                    t = time.monotonic()
                    item["packed" if packed else "ordinary"] = measure(**spec,packed=packed)
                    print(spec,"packed" if packed else "ordinary",f"{time.monotonic()-t:.2f}s",flush=True)
                    gc.collect()
                check(spec,item)
            except Exception:
                item["error"] = traceback.format_exc().replace(str(Path.home()),"~")
                raise
            finally:
                print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            jax.clear_caches()
            gc.collect()


def audit(file):
    leaves = n = cases = 0
    for spec,line in zip(design(),file.read_text().splitlines(),strict=True):
        result = json.loads(line)
        require("error" not in result,result.get("error"))
        check(spec,result)
        leaves += len(result["ordinary"]["state"])
        cases += 1
        n += result["ordinary"]["summary"]["steps"]
    print(f"PASS {cases} qualification pairs, {leaves} exact state leaf pairs, "
          f"{n:,} decisions per mode with identical masks, rewards, weights and diagnostics")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--collect",action="store_true")
    args = p.parse_args()
    if args.collect:
        run(args.file)
    audit(args.file)
