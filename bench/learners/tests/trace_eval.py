"""Small CPU oracle replay with padded lanes, truncations and restored policies."""
import json
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

from isolation import invoke, ROOT

sys.path.insert(0,str(ROOT/"bench/learners/reference"))
sys.path.insert(0,str(ROOT/"bench/learners"))
from campaign import TASKS
from differential import setup, token


def insist(condition, *details):
    if not condition:
        raise AssertionError(details)


def draw(seed,lane,t):
    """The scalar evaluation stream. The address counts decisions within this game."""
    x,y = t,lane+(1<<28)
    for _ in range(10):
        hi,lo = divmod(0xd256d193*x,2**32)
        x,y = (hi^y^seed)&0xffffffff,lo
        seed += 0x9e3779b9
    return (x>>8)/(2**24)


def verify_game(env,record,seed,lane):
    """Check the first end, every action, all rewards and the terminal state."""
    key = (int(seed)<<32)|(1<<31)|(lane<<23)
    label = (seed,lane)
    insist(record["type"]=="game" and record["reset"]==f"{key:016x}" and
           record["seed"]==seed and record["episode"]==lane,"evaluation stream",label)
    actions = record["actions"]
    steps = record["steps"]
    insist(len(actions)==steps>0 and (record["terminated"] or record["truncated"]),"incomplete tape",label)
    result = record["result"]
    env.reset(seed=key)
    for i,ch in enumerate(actions,1):
        action = ord(ch)-48
        insist(0<=action<env.action_space.n,"action",label,i,ch)
        _,reward,term,trunc,_ = env.step(action)
        if i<steps:
            insist(not (reward or term or trunc),"early reward or boundary",label,i)
    pose = [int(v) for v in (*env.agent_pos,env.agent_dir)]
    insist(steps==env.step_count and term==record["terminated"] and trunc==record["truncated"],
           "end",label)
    insist(record["pose"]==pose and token(env.carrying)==record["inventory"],"final state",label)
    insist(struct.pack("<f",reward)==struct.pack("<f",record["reward"]),"FP32 reward",label)
    sign = int(reward>0)-int(reward<0)
    insist(result==sign,"result",label)
    return struct.pack("<fiii",reward,steps,sign,0)


def digest(tape):
    h = 14695981039346656037
    for b in tape:
        h = ((h^b)*1099511628211)&0xffffffffffffffff
    return f"{h:016x}"


KEYS = [731,0x800002df,4294967295]


def verify(task,uniform):
    with tempfile.TemporaryDirectory() as tmp:
        base = ["--env","minigrid-"+TASKS[task],"--learners",len(KEYS),
                "--seeds",",".join(map(str,KEYS)),"--steps-per-learner",1297,
                "--envs-per-learner",17,"--horizon",16,"--layers",1,"--hidden",16,
                "--epochs",1,"--eval-episodes",19]
        if uniform:
            flags = [*base,"--mode","eval","--random-policy"]
            normal = invoke(flags)
        else:
            folder = Path(tmp)/"models"
            normal = invoke([*base,"--save-dir",folder])
            flags = [*base,"--mode","eval","--resume-dir",folder]
        rows = invoke([*flags,"--trace-eval"])
    assert rows[-1]["training_decisions"]==rows[-1]["optimizer_updates"]==0
    assert rows[-1]["evaluation_decisions"]==normal[-1]["evaluation_decisions"]
    previous = [r for r in normal if r["type"]=="policy"]
    current = [r for r in rows if r["type"]=="policy"]
    games = [r for r in rows if r["type"]=="game"]
    assert len(games)==19*len(KEYS)
    _,env = setup(task)
    for i,seed in enumerate(KEYS):
        if uniform:
            for j in range(19):
                observed = games[i*19+j]["actions"]
                predicted = "".join(str(int(np.float32(draw(seed,j,t)*int(env.action_space.n))))
                                    for t in range(len(observed)))
                assert observed==predicted,(task,seed,j)
        actual = b"".join(verify_game(env,games[i*19+j],seed,j) for j in range(19))
        assert digest(actual)==previous[i]["eval_digest"]==current[i]["eval_digest"]
        assert previous[i]["weight_digest"]==current[i]["weight_digest"]
    env.close()
    return dict(task=TASKS[task],random=uniform,games=len(games),
                decisions=rows[-1]["evaluation_decisions"],timeouts=sum(g["truncated"] for g in games))


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--tasks",type=int,nargs="+",default=range(16))
    opts = p.parse_args()
    err = invoke(["--env","minigrid-empty-8x8","--trace-eval"],2)
    assert "--mode eval" in err
    for task in opts.tasks:
        for uniform in [True,False]:
            print(json.dumps(verify(task,uniform),sort_keys=True),flush=True)
