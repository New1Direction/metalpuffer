"""Validate the independent NumPy controller against 16 live training tapes."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from isolation import ROOT, invoke
sys.path.insert(0,str(ROOT/"bench/learners/reference"))
from games import TASKS, plan, digest
from policy import Inputs, Policy, make_env, half, arguments, play
from release import replace
from updates import RECORD, Model

ENVIRONMENTS = 5
HORIZON = 128
MAX_ABS_PROBABILITY = .002


def check(task,folder):
    seed = 3_972_001+task
    args = plan(task)[1]
    args = args[:args.index("--mode")]+["--no-pose-cache"]
    for key,value in (("--seed",seed),("--learners",1),("--envs-per-learner",ENVIRONMENTS),
                      ("--horizon",HORIZON),("--steps-per-learner",ENVIRONMENTS*HORIZON),("--epochs",1)):
        replace(args,key,value)
    replace(args,"--eval-episodes",1)
    initial = invoke([*args,"--mode","eval","--dump",folder/"initial"])
    weights = np.fromfile(folder/"initial/weights.bin","<f4")
    replace(args,"--eval-episodes",0)
    train = invoke([*args,"--dump",folder/"train"])
    cfg = train[0]
    for rows in (initial,train):
        assert next(r for r in rows if r["type"]=="initial")["weight_digest"]==digest(weights.tobytes())
    policy = Policy(cfg,weights)
    obs = np.fromfile(folder/"train/x.bin","<f2",count=16*cfg["inputs"]*(1+HORIZON))
    obs = obs.reshape(-1,16,cfg["inputs"])
    records = np.fromfile(folder/"train/records.bin",RECORD).reshape(-1,16)
    heads = np.fromfile(folder/"train/heads.bin","<f4").reshape(-1,16,8)
    env = make_env(task)
    peak = 0.
    games = 0
    error = 0.
    for lane in range(ENVIRONMENTS):
        reset = True
        ep = 0
        probabilities = []
        for t in range(HORIZON):
            if reset:
                public,_ = env.reset(seed=(seed<<32)+(lane<<23)+ep)
                ep += 1
                games += 1
                parser = Inputs(task,cfg,public["mission"])
                assert parser.public==arguments(task,public["mission"])
                carry = np.zeros(cfg["hidden"])
                previous = None
            r = records[t,lane]
            assert r["first"]==reset
            x = parser.read(public,previous)
            np.testing.assert_array_equal(half(x),obs[t,lane],err_msg=f"{TASKS[task]} {lane} {t}")
            p,carry = policy.distribution(x,carry)
            probabilities.append(p)
            v = heads[t,lane,:cfg["actions"]].astype(float)
            q = np.exp(v-v.max())
            peak = max(peak,float(np.max(np.abs(p-q/q.sum()))))
            previous = int(r["action"])
            public,reward,term,trunc,_ = env.step(previous)
            reset = term or trunc
            assert r["reward"]==np.float32(reward) and r["end"]==term+2*trunc
        m = Model(cfg)
        z = m.forward(weights.astype(float),obs[:-1,lane:lane+1].astype(float),
                      records["first"][:-1,lane:lane+1])[:,0,:cfg["actions"]]
        q = np.exp(z-z.max(axis=1,keepdims=True))
        error = max(error,float(np.max(np.abs(probabilities-q/q.sum(axis=1,keepdims=True)))))
    assert peak<=MAX_ABS_PROBABILITY and error<=1e-12,(task,peak,error)
    result = play(env,task,cfg,policy,seed,0)
    assert 0<result["steps"]<=env.unwrapped.max_steps
    env.close()
    return dict(task=TASKS[task],decisions=ENVIRONMENTS*HORIZON,games=games,
                max_probability_error=peak,max_difference_fp64_fixture=error)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks",type=int,nargs="+",default=range(16))
    args = p.parse_args()
    for task in args.tasks:
        with tempfile.TemporaryDirectory() as name:
            print(json.dumps(check(task,Path(name)),sort_keys=True),flush=True)
