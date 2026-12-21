"""Check the in-training RGB pooling against actual unmodified Farama frames."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from camera import setup,mission,RECORD
from campaign import TASKS
from isolation import invoke

LANES = 4
TICKS = 16
SEED = 2_990_401


def inputs(env,obs,args,pov,d,fmt):
    pixels = env.get_frame(tile_size=8,agent_pov=pov)
    h,w = (7,7) if pov else (env.height,env.width)
    assert pixels.shape==(8*h,8*w,3)
    a,b,syntax = args[:3]
    x = np.zeros(d,np.float32)
    x[int(obs["direction"])] = 1
    x[4:9] = [(a&15)/8,((a>>4)&7)/5,(b&15)/8,((b>>4)&7)/5,syntax/4]
    sums = pixels.reshape(h,8,w,8,3).sum(axis=(1,3),dtype=np.uint32)
    x[12:12+3*h*w] = sums.ravel().astype(np.float32)/np.float32(255*64)
    return x.astype(fmt)


def check(i,pov,half,dest):
    mode = "rgb-first-person" if pov else "rgb"
    prec = "fp16" if half else "fp32"
    fmt = np.float16 if half else np.float32
    seed = SEED+i
    rows = invoke(["--env","minigrid-"+TASKS[i],"--seed",seed,"--learners",1,
                   "--obs",mode,"--envs-per-learner",LANES,"--horizon",TICKS,
                   "--arch","mlp","--layers",1,"--hidden",16,"--epochs",1,"--"+prec,
                   "--steps-per-learner",TICKS*LANES,"--eval-episodes",0,"--dump",dest])
    d = rows[0]["inputs"]
    label,env = setup(i)
    side = 49 if pov else env.width*env.height
    assert d==((12+3*side+15)//16)*16
    x = np.fromfile(dest/"x.bin",fmt,count=(TICKS+1)*16*d).reshape(-1,16,d)
    actions = np.fromfile(dest/"records.bin",RECORD).reshape(-1,16)
    worst = 0.
    for lane in range(LANES):
        episode,reset = 0,True
        for t in range(TICKS+1):
            if reset:
                obs = env.reset(seed=(seed<<32)+(lane<<23)+episode)[0]
                args = mission(env,i)
                episode += 1
            expected = inputs(env,obs,args,pov,d,fmt)
            error = abs(x[t,lane].astype(float)-expected.astype(float))
            worst = max(worst,float(error.max()))
            # Raw pixels are checked exactly in reference/edges.py. For the
            # float32 division allow one absolute ULP at 1, require identical
            # storage bits for the half-precision operand.
            if not np.all(error<=(0. if half else 2.**-23)):
                j = int(error.argmax())
                raise AssertionError((label,mode,prec,t,lane,j,x[t,lane,j],expected[j]))
            if t==TICKS:
                break
            sample = actions[t,lane]
            assert sample["first"]==reset
            obs,r,term,trunc,_ = env.step(int(sample["action"]))
            assert sample["end"]==term+2*trunc and sample["reward"]==np.float32(r)
            reset = term or trunc
    env.close()
    return dict(task=label,view=mode,precision=prec,decisions=TICKS*LANES,
                frames=(TICKS+1)*LANES,max_error=worst)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks",type=int,nargs="+",default=range(16))
    opts = parser.parse_args()
    for i in opts.tasks:
        for pov in [False,True]:
            for half in [False,True]:
                with tempfile.TemporaryDirectory() as work:
                    report = check(i,pov,half,Path(work)/"buffers")
                    print(json.dumps(report),flush=True)
