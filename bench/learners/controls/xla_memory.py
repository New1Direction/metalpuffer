"""Compile a population and inspect all live compiler buffers before training."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import jax

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"navix_compare"))
from agents import check_pin, key_set, matched
from bridge import E, NAMES


def bytes_for(executable):
    analysis = executable.memory_analysis()
    sizes = {key:getattr(analysis,key) for key in dir(analysis) if key.endswith("_size_in_bytes")}
    if not sizes:
        raise RuntimeError("Backend did not expose compiler memory estimates")
    assigned = sum(sizes[key+"_size_in_bytes"] for key in ("argument","output","temp"))
    assigned -= sizes["alias_size_in_bytes"]
    return dict(sizes=sizes,compiler_bytes=assigned)


def setup(task,n,seed,budget,packed):
    ids = list(range(seed,seed+n))
    keys = key_set(ids)
    agent = matched(task,ids,keys,budget,True)
    if packed:
        from packed import compress
        agent = compress(agent)
    return agent,jax.block_until_ready(keys)


def probe(task,n,budget,packed):
    pin = check_pin()
    seed = 8_300_001+10_000*task
    agent,keys = setup(task,n,seed,budget,packed)
    begin = time.perf_counter()
    executable = jax.jit(jax.vmap(agent.train)).lower(keys).compile()
    elapsed = time.perf_counter()-begin
    return dict(navix=pin,jax=jax.__version__,backend=jax.default_backend(),
                platform=sys.platform,task=task,learners=n,environments=n*E,
                decisions_each=budget,packed=packed,first_seed=seed,
                compile_seconds=elapsed,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*
                (1 if sys.platform=="darwin" else 1024),**bytes_for(executable))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--task",type=int,choices=NAMES,default=5)
    p.add_argument("--learners",type=int,choices=(32,64,128,256,512),default=512)
    p.add_argument("--budget",type=int,choices=(100_000,1_000_000),default=1_000_000)
    p.add_argument("--packed",action="store_true")
    opt = p.parse_args()
    item = probe(opt.task,opt.learners,opt.budget,opt.packed)
    with opt.file.open("x") as out:
        print(json.dumps(item,indent=2,allow_nan=False),file=out)
    print(json.dumps(item,allow_nan=False))
