"""Check inferred inventory only against the public sequence of observations."""
from pathlib import Path
import tempfile

import numpy as np

from camera import RECORD, setup, mission, reference
from campaign import TASKS
from isolation import invoke, identity


def verify(root, task, view):
    seed,n,t = 77401+task,16,512
    rows = invoke(["--env","minigrid-"+TASKS[task],"--seed",seed,"--obs",view,
                   "--encoder","objects","--hidden",16,"--layers",1,"--epochs",1,
                   "--item-memory","--interaction-gains","5,3,4,5","--horizon",t,
                   "--envs-per-learner",n,"--steps-per-learner",t*n,"--eval-episodes",0,
                   "--dump",root])
    d = rows[0]["inputs"]
    assert d == 176 and rows[0]["item_memory"] and not rows[0]["pose_cache"]
    x = np.fromfile(root/"x.bin","<f4",count=(t+1)*n*d).reshape(-1,n,d)
    rec = np.fromfile(root/"records.bin",RECORD).reshape(-1,n)
    name,env = setup(task)
    pickups = drops = 0
    for lane in range(n):
        restart = True
        episode = 0
        for i in range(t+1):
            if restart:
                obs = env.reset(seed=(seed<<32)+(lane<<23)+episode)[0]
                args = mission(env,task)
                episode += 1
                held = None
                last = None
            syms = reference(env,obs,args,view,"objects",d)
            kind = int(np.argmax(syms[37:48]))
            color = int(np.argmax(syms[150:156]))
            portable = kind in (5,6,7)
            if last:
                old,action = last
                if action==3 and old[0] in (5,6,7) and kind==1:
                    held = old
                    pickups += 1
                if action==4 and old[0]==1 and portable:
                    held = None
                    drops += 1
            expected = np.zeros(16)
            expected[int(bool(held))] = 1
            if held:
                expected[2+held[0]-5] = 1
                expected[5+held[1]] = 1
            expected[11] = portable and held is None
            expected[12] = bool(held) and kind==1
            expected[13] = held==(5,color) and kind==4
            if not np.array_equal(expected,x[i,lane,160:]):
                raise AssertionError((task,i,lane,expected,x[i,lane,160:]))
            if i==t:
                break
            action = int(rec[i,lane]["action"])
            last = (kind,color),action
            obs,r,term,trunc,_ = env.step(action)
            assert rec[i,lane]["end"] == term+2*trunc and rec[i,lane]["reward"] == np.float32(r)
            restart = term or trunc
    env.close()
    print("PASS",name,view,t*n,"decisions",pickups,"pickups",drops,"drops",flush=True)
    return pickups,drops


def continuity(folder):
    seeds = [177,301,98172]
    params = ["--env","minigrid-obstructedmaze","--item-memory","--history","--encoder","objects",
              "--layers",1,"--hidden",32,"--interaction-init","--eval-episodes",21,
              "--learners",len(seeds),"--steps-per-learner",12345,"--fp16","--horizon",36]
    def run(label,extra,order=seeds):
        dest = folder/label
        rows = invoke([*params,"--seeds",",".join(map(str,order)),"--save-dir",dest,*extra])
        return identity(rows,order,dest)
    cut = 4069
    plain = run("orig",["--eval-at",cut])
    assert plain == run("reverse",["--sequential","--eval-at",cut],seeds[::-1])
    run("part",["--stop-at",cut])
    assert plain == run("resume",["--resume-dir",folder/"part"])
    assert "encoder" in invoke(["--env","minigrid-doorkey-8x8","--item-memory"],2)
    print("PASS item memory across reorder and resume")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        counts = [verify(folder/f"{i}-{v}",i,v)
                  for i in (5,10,15,13,12,3) for v in ("full","first-person")]
        assert min(map(sum,zip(*counts))) > 50
        continuity(folder)
