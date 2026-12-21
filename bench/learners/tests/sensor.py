"""Compare every MemoryS9 sensor entry to public observations from Farama."""
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from camera import reference, setup
from isolation import invoke
from kernel_lab import fingerprint


def oracle():
    name,env = setup(10)
    assert name=="MiniGrid-MemoryS9-v0"
    out = np.zeros((4,7,7,4,128),np.float32)
    seen = set()
    public = {}
    overlap = 0
    for seed in range(200):
        env.reset(seed=seed)
        cue,top,bottom = [int(env.grid.get(x,y).encode()[0]) for x,y in [(1,3),(7,2),(7,6)]]
        assert {top,bottom}=={5,6} and cue in (5,6)
        kind = 2*(cue-5)+top-5
        if kind in seen:
            continue
        seen.add(kind)
        for y in range(1,8):
            for x in range(1,8):
                for d in range(4):
                    env.agent_pos = (x,y)
                    env.agent_dir = d
                    obs = env.gen_obs()
                    row = reference(env,obs,(0,0,0),"first-person","relative",128)
                    out[kind,y-1,x-1,d] = row
                    key = (obs["image"].tobytes(),obs["direction"],obs["mission"])
                    if key in public:
                        assert np.array_equal(public[key][1],row)
                        if public[key][0]!=kind:
                            overlap += 1
                    else:
                        public[key] = (kind,row)
        if len(seen)==4:
            break
    env.close()
    assert len(seen)==4 and overlap>0
    print("Public views",len(public),"shared across layouts",overlap)
    return out


def check(folder,expected,precision):
    args = ["--env","minigrid-memory","--obs","first-person","--encoder","relative",
            "--history","--arch","mingru","--hidden",16,"--layers",1,"--learners",16,
            "--envs-per-learner",17,"--steps-per-learner",4007,"--horizon",16,
            "--eval-episodes",11,"--seed",3_985_001,"--epochs",3,"--minibatches",2,precision]
    fast = invoke([*args,"--dump",folder])
    live = invoke([*args,"--no-pose-cache"])
    assert fast[0]["pose_cache"] and not fast[0]["project_poses"] and not live[0]["pose_cache"]
    assert fingerprint(fast)==fingerprint(live)
    typ = np.float16 if precision=="--fp16" else np.float32
    table = np.fromfile(folder/"poses.bin",typ).reshape(expected.shape)
    golden = expected.astype(typ)
    assert np.array_equal(table,golden), (precision,np.argwhere(table!=golden)[:5])
    print(precision,len(table.reshape(-1,128)),hashlib.sha256(table).hexdigest())


if __name__=="__main__":
    expected = oracle()
    with tempfile.TemporaryDirectory() as tmp:
        for precision in ["--fp16","--fp32"]:
            check(Path(tmp)/precision,expected,precision)
    print("PASS 1,568 MemoryS9 camera entries and 32 paired policies")
