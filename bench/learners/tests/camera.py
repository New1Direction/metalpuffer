"""Compare fused policy inputs with public Farama observation fields."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"reference"))
from campaign import TASKS
from differential import setup, mission
from isolation import invoke
from updates import RECORD


def scalar(t):
    k,c,s = t&15,(t>>4)&7,t>>7
    return [-1.,0.,-.75,.125+c/64,.25-.375*s+c/64,.625+c/64,.5+c/64,
            .75+c/64,1.,-.625,.875+s/64][k]


def reference(env, obs, arguments, view, encoding, length):
    y = np.zeros(length,dtype=np.float32)
    direction = int(obs["direction"])
    y[direction] = 1
    a,b,syntax = arguments[:3]
    y[4:9] = [(a&15)/8,((a>>4)&7)/5,(b&15)/8,((b>>4)&7)/5,syntax/4]
    if view == "full":
        x0,y0 = map(int,env.agent_pos)
        board = env.grid.encode()
        board[x0,y0] = (10,0,direction)
        y[9:11] = np.float32([2*x0/(env.width-1),2*y0/(env.height-1)])-1
        dx,dy = map(int,env.dir_vec)
    else:
        board = obs["image"]
        x0,y0 = 3,6
        dx,dy = 0,-1
    board = board.transpose(1,0,2).astype(int)
    best = {}
    for (row,col) in np.ndindex(board.shape[:2]):
        k,c,s = map(int,board[row,col])
        symbol = k+16*c+128*s
        if encoding == "compact":
            y[12+row*board.shape[1]+col] = scalar(symbol)
            continue
        x,v = col-x0,row-y0
        f,r = dx*x+dy*v,dx*v-dy*x
        if -1 <= f <= 3 and -2 <= r <= 2:
            y[12+(3-f)*5+r+2] = scalar(symbol)
        if f == 1 and not r:
            y[37+k] = 1.
            if encoding == "objects":
                y[150+c] = 1.
                if k == 4:
                    y[156+s] = 1.
        if k <= 3 or k == 10:
            continue
        slots = [{4:1,5:2,6:3,7:4,8:0,9:5}[k]]
        if symbol == a:
            slots.append(6)
        if symbol == b:
            slots.append(7)
        if encoding == "objects" and k == 4:
            slots.extend((8+c,14+s))
        norm = abs(f)+abs(r)+1
        for i in slots:
            if norm < best.get(i,1000):
                best[i] = norm
                y[48+i*6:54+i*6] = [f/norm,r/norm,np.sign(f),np.sign(r),1/norm,scalar(symbol)]
    return y


def check(task, view, enc, folder, steps):
    seed = 72000+task
    rows = invoke(["--env","minigrid-"+TASKS[task],"--dump",folder,"--seed",seed,
                   "--obs",view,"--encoder",enc,"--hidden",16,"--layers",1,"--epochs",1,
                   "--envs-per-learner",3,"--horizon",steps,"--steps-per-learner",3*steps,
                   "--eval-episodes",0])
    d = rows[0]["inputs"]
    tape = np.fromfile(folder/"records.bin",RECORD).reshape(-1,16)
    if rows[0].get("project_poses"):
        ids = np.fromfile(folder/"poseids.bin","<u2").reshape(-1,16)
        x = np.fromfile(folder/"poses.bin","<f4").reshape(-1,d)[ids]
    else:
        x = np.fromfile(folder/"x.bin","<f4",count=(steps+1)*16*d).reshape(-1,16,d)
    label, env = setup(task)
    max_error = 0.
    for lane in range(3):
        episode = 0
        reset = True
        for t in range(steps+1):
            if reset:
                obs = env.reset(seed=(seed<<32)+(lane<<23)+episode)[0]
                args = mission(env,task)
                episode += 1
            expected = reference(env,obs,args,view,enc,d)
            err = abs(expected-x[t,lane])
            max_error = max(max_error,float(err.max()))
            if not np.all(err <= 1.5e-7):
                i = int(err.argmax())
                raise AssertionError((label,view,enc,t,lane,i,x[t,lane,i],expected[i]))
            if t == steps:
                break
            sample = tape[t,lane]
            assert sample["first"] == reset
            obs, rew, term, trunc, _ = env.step(int(sample["action"]))
            assert sample["end"] == term+2*trunc and sample["reward"] == np.float32(rew)
            reset = term or trunc
    env.close()
    return dict(task=label,view=view,encoder=enc,max_error=max_error,decisions=3*steps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks",type=int,nargs="+",default=range(16))
    p.add_argument("--steps",type=int,default=96)
    p.add_argument("--encoder",nargs="+",default=["relative","objects","compact"])
    opts = p.parse_args()
    for i in opts.tasks:
        for encoder in opts.encoder:
            for view in ("full","first-person"):
                with tempfile.TemporaryDirectory() as tmp:
                    report = check(i,view,encoder,Path(tmp)/"data",opts.steps)
                    print(json.dumps(report),flush=True)
