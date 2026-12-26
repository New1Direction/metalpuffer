#!/usr/bin/env python3
"""Cross-engine replay and gradient diagnosis on the registered rollout."""
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import optax
from navix.agents.ppo import Buffer, TrainingState

from agents import check_pin, key_set, matched, predict
from bridge import E, T, NAMES, PASSES, HERE, Engine, metal_options, digest

sys.path.insert(0,str(HERE.parent/"tests"))
from updates import LIMITS, RECORD, draw

ROOT = HERE.parents[2]


def same(a,b,name):
    if not np.array_equal(a,b):
        raise ValueError(f"{name} mismatch {np.shape(a)} vs {np.shape(b)}")


def reference_update(agent,params,x,clocks,r):
    """Pinned evaluate_experience, ppo_loss and optimizer on aligned data."""
    model = agent.network
    def fn(method=None):
        return jax.vmap(partial(model.apply,method=method),in_axes=(None,0,0,0))

    # PPO.train uses injected hyperparameters, which changes when
    # Optax rounds beta and 1-beta. Preserve the schedule even on the
    # shared one-rollout diagnostic with one full batch per epoch.
    h = agent.hparams
    def rate(count):
        return h.lr*(1.-(count//(h.num_minibatches*h.num_epochs))/(h.budget//(E*T)))
    tx = optax.chain(optax.clip_by_global_norm(h.max_grad_norm),
                     optax.inject_hyperparams(optax.adam)(learning_rate=rate,eps=1e-5))
    state = TrainingState.create(apply_fn=fn(),params={"params":params},tx=tx,env_state=(),
                                 rng=jax.random.PRNGKey(0),frames=E*T,epoch=0,carry=(),
                                 policy=fn("policy"),value_fn=fn("value"))
    experience = Buffer(carry=(),done=r["end"]!=0,action=r["action"],reward=r["reward"],
                        log_prob=r["logp"],obs=x[:-1],info={},t=clocks[:-1],state=())
    checkpoints = []
    for _ in range(PASSES):
        prior = state.params
        _,bootstrap = state.value_fn(prior,(),x[-1],clocks[-1]==0)
        v,a,target = agent.evaluate_experience(state,experience,bootstrap)
        batch = jax.tree.map(lambda z:z.reshape((T*E,)+z.shape[2:]),(experience,a,target,v))
        grad,_ = jax.grad(agent.ppo_loss,has_aux=True)(prior,*batch)
        state,_ = agent.sgd_step(state,batch)
        moments = state.opt_state[1].inner_state[0]
        head = jax.vmap(jax.vmap(predict,in_axes=(None,0)),in_axes=(None,0))(prior["params"],x[:-1])
        checkpoints.append(dict(value=v,adv=a,target=target,head=head,gradient=grad["params"],
                                weights=state.params["params"],momentum=moments.mu["params"],
                                variance=moments.nu["params"]))
    return checkpoints


def capture(work,task,seeds,mode,objects=False):
    folder = work/mode
    options = metal_options(task,seeds,T*E,objects)
    if mode=="eval":
        options[-1] = 1
    elif mode=="first":
        # Stop after the first full-batch update. The one-rollout
        # schedule gives both passes identical starting rates.
        options[options.index("--epochs")+1] = 1
        mode = "train"
    cmd = ["./metalpuffer",*map(str,options),"--mode",mode,"--dump",str(folder),"--jsonl","-"]
    lines = subprocess.check_output(cmd,cwd=ROOT,text=True,timeout=120)
    rows = [json.loads(x) for x in lines.splitlines()]
    summary = rows[-1]
    if (summary["type"]!="summary" or summary["faults"] or
            summary["training_decisions"]!=(len(seeds)*T*E if mode=="train" else 0)):
        raise ValueError(summary)


def replay(engine,seeds,records,x):
    start = np.array([[(seed,e) for e in range(E)] for seed in seeds],np.uint32)
    state,obs,t,_,_ = engine.advance(start)
    clocks = [t]
    for k in range(T):
        same(obs,x[:,k],"observation")
        r = records[:,k]
        same(t==0,r["first"],"reset")
        state,obs,t,reward,ends = engine.advance(state,r["action"])
        same(ends,r["end"],"termination")
        same(reward,r["reward"],"reward")
        clocks.append(t)
    same(obs,x[:,-1],"bootstrap")
    same(state[...,3],np.full((len(seeds),E),T),"decisions")
    return np.stack(clocks,axis=1)


def chosen(head,n,seed,stream):
    logits = np.asarray(head[:,:,:n],np.float64)
    p = np.exp(logits-logits.max(axis=2,keepdims=True))
    p /= p.sum(axis=2,keepdims=True)
    u = np.array([[draw(seed,e|stream,t) for e in range(E)] for t in range(T)])
    return (p.cumsum(axis=2)<=u[:,:,None]).sum(axis=2)


def diagnostic(task,work,objects=False):
    start = (6_250_001 if objects else 6_010_001)+100*task
    seeds = [start,start+1]
    count = len(seeds)
    engine = Engine(task,objects)
    D = engine.spec.inputs
    keys = key_set(seeds)
    agent = matched(task,seeds,keys,E*T,objects)
    for mode in ["eval","first","train"]:
        capture(work,task,seeds,mode,objects)
    def read(name,fmt=np.float32,mode="train"):
        return np.fromfile(work/mode/(name+".bin"),fmt).reshape(count,-1)
    init = read("weights",mode="eval")
    same(init,engine.weights(seeds),"initial weights")
    def setup(k):
        k,model = jax.random.split(k)
        _,env = jax.random.split(k)
        w = agent.network.init(model,(),jnp.zeros((D,)),False)
        game = jax.vmap(agent.env.reset)(jax.random.split(env,E))
        return w,game
    w,game = jax.jit(jax.vmap(setup))(keys)
    same(w["params"],init,"vmap(init)")
    records = read("records",RECORD).reshape(count,T+1,E)[:,:T]
    initial_records = read("records",RECORD,"first").reshape(count,T+1,E)[:,:T]
    for k in ("end","reward","action","first","logp"):
        same(initial_records[k],records[k],"on-policy "+k)
    x = read("x")[:,:(T+1)*E*D].reshape(count,T+1,E,D)
    same(x,read("x",mode="first")[:,:(T+1)*E*D].reshape(x.shape),"first inputs")
    same(game.observation,x[:,0],"vmap(reset)")
    clocks = replay(engine,seeds,records,x)
    errors = {}
    per_epoch = [{} for _ in range(PASSES)]
    def compare(field,ref,test):
        err = float(np.max(np.abs(np.asarray(test)-np.asarray(ref))))
        if not np.isfinite(err) or err>LIMITS["fp32"][field]:
            raise ValueError((task,field,err,LIMITS["fp32"][field]))
        errors[field] = max(errors.get(field,0.),err)
        per_epoch[epoch][field] = max(per_epoch[epoch].get(field,0.),err)
    update = jax.jit(partial(reference_update,agent))
    heads = jax.jit(jax.vmap(jax.vmap(predict,in_axes=(None,0)),in_axes=(None,0)))
    for i,seed in enumerate(seeds):
        epoch = 0
        r = initial_records[i]
        obs,params = x[i,:T],init[i]
        logits = heads(params,obs)
        cpu = engine.forward(params,obs)
        compare("head",logits,cpu)
        same(chosen(logits,engine.actions,seed,0),r["action"],"training CDF")
        same(chosen(logits,engine.actions,seed,0x10000000),
             engine.choices(seed,cpu),"evaluation CDF")
        lp = jax.nn.log_softmax(logits[:,:,:engine.actions])
        compare("logp",np.take_along_axis(np.asarray(lp),r["action"][...,None],2)[...,0],r["logp"])
        data = {k:r[k] for k in ("reward","action","logp","end")}
        passes = update(params,x[i],clocks[i],data)
        for epoch,(mode,metrics) in enumerate(zip(("first","train"),passes,strict=True)):
            tape = (initial_records if epoch==0 else records)[i]
            for field in ["adv","value","target"]:
                compare(field,metrics[field],tape[field])
            compare("head",metrics["head"],read("heads",mode=mode)[i].reshape(T+1,E,8)[:-1])
            for name,file in [("gradient","grad"),("weights","weights"),("momentum","m"),("variance","v")]:
                compare(name,metrics[name],read(file,mode=mode)[i])
            for model in (np.asarray(metrics["weights"]),read("weights",mode=mode)[i]):
                compare("head",heads(model,obs),engine.forward(model,obs))
    return dict(task=task,seeds=seeds,actions=engine.actions,stored=engine.spec.params,
                decisions=T*E*count,resets=int((records["end"]!=0).sum()),
                init_sha256=digest(init),features_sha256=digest(x),max_abs=errors,by_epoch=per_epoch)


if __name__=="__main__":
    print(json.dumps(dict(pin=check_pin(),devices=list(map(str,jax.devices())),
                          limits=LIMITS["fp32"])),flush=True)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects",action="store_true")
    parser.add_argument("tasks",type=int,nargs="*")
    args = parser.parse_args()
    for task in (args.tasks or NAMES):
        with tempfile.TemporaryDirectory() as d:
            print(json.dumps(diagnostic(task,Path(d),args.objects),sort_keys=True,allow_nan=False),flush=True)
