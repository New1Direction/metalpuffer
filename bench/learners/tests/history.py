"""Rebuild a lane's complete policy history with Farama's public observations."""
import tempfile
from pathlib import Path

import numpy as np

from camera import setup, mission, reference, RECORD
from isolation import identity, invoke
from campaign import TASKS


def verify(folder, task, view, enc, precision):
    lanes, t, seed = 4, 256, 345678
    flags = ["--env","minigrid-"+TASKS[task],"--seed",seed,"--history","--hidden",16,
             "--layers",1,"--epochs",1,"--obs",view,"--encoder",enc,"--"+precision,
             "--steps-per-learner",t*lanes,"--envs-per-learner",lanes,"--horizon",t,
             "--eval-episodes",0,"--dump",folder]
    rows = invoke(flags)
    d = rows[0]["inputs"]
    assert d == (128 if enc=="relative" else 192)
    assert not rows[0]["pose_cache"] and rows[0]["history"]
    dtype = np.float16 if precision=="fp16" else np.float32
    data = np.fromfile(folder/"x.bin",dtype,count=(t+1)*16*d).reshape(-1,16,d)
    tape = np.fromfile(folder/"records.bin",RECORD).reshape(-1,16)
    histories = np.fromfile(folder/"context.bin","<u4").reshape(-1,8)
    label,env = setup(task)
    worst = 0.
    resets = 0
    for lane in range(lanes):
        episode = 0
        reset = True
        for tick in range(t+1):
            if reset:
                obs = env.reset(seed=(seed<<32)+(lane<<23)+episode)[0]
                args = mission(env,task)
                episode += 1
                resets += 1
                first = np.zeros(6,np.float32)
                latest = first.copy()
                counts = first.copy()
            y = reference(env,obs,args,view,enc,d).astype(dtype).astype(np.float32)
            objects = y[48:84].reshape(6,6)
            freq = counts / max(1,counts.sum())
            y[-32:-2] = np.concatenate([first,freq,first@objects,latest@objects,freq@objects])
            err = np.abs(data[tick,lane,-32:].astype(float)-y[-32:].astype(dtype))
            worst = max(worst, float(err.max()))
            assert np.all(err <= (1e-3 if precision=="fp16" else 1e-6)), (label,view,enc,tick,lane,err)
            if tick == t:
                break
            seen = (objects[:,4] > 0).astype(np.float32)
            if seen.any():
                if not first.any():
                    first = seen
                latest = seen
                counts += seen
            sample = tape[tick,lane]
            assert sample["first"] == reset
            obs, reward, term, trunc, _ = env.step(int(sample["action"]))
            assert sample["reward"] == np.float32(reward) and sample["end"] == term+2*trunc
            reset = term or trunc
        if not reset:
            bits = 2**np.arange(6)
            np.testing.assert_array_equal(histories[lane],np.r_[counts, first@bits, latest@bits])
    env.close()
    print("PASS", label, view, enc, precision, lanes*t, "decisions",resets,"resets",worst,"max abs",flush=True)


def continuity(root):
    seeds = [19233,1788,1987]
    base = ["--env","minigrid-memory","--history","--layers",1,"--arch","mingru","--hidden",32,
            "--steps-per-learner",8051,"--obs","first-person","--fp16","--eval-episodes",13,
            "--learners",len(seeds),"--envs-per-learner",17,"--horizon",18,"--minibatches",3]

    def trial(tag, flags, keys=seeds):
        folder = root/tag
        rows = invoke([*base,"--seeds",",".join(map(str,keys)),"--save-dir",folder,*flags])
        return identity(rows,keys,folder)
    cut = 2290
    target = trial("main",["--eval-at",cut])
    assert target == trial("reverse",["--eval-at",cut,"--sequential"],seeds[::-1])
    trial("cut",["--stop-at",cut])
    assert target == trial("resume",["--resume-dir",root/"cut"])
    assert "symbolic" in invoke([*base,"--encoder","compact"],2)
    print("PASS history checkpoint resume, permutation and sequential training")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        for i in (10,1,5,8,15,12):
            for view in ("first-person","full"):
                for encoder,fp in (("relative","fp16"),("objects","fp32")):
                    verify(root/f"{i}-{view}-{encoder}",i,view,encoder,fp)
        continuity(root)
