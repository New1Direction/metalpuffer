#!/usr/bin/env python3
"""One pinned NAVIX job in its own process. Never time only dispatch."""
import time


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


BEGIN = now()

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import resource
import sys

import jax
import jaxlib
import numpy as np
from agents import key_set, check_pin, matched, stock
from bridge import NAMES, E, digest

IMPORTED = now()


def require(value,reason):
    if not value:
        raise ValueError(reason)


def extract(agent,args,state,logs):
    h = agent.hparams
    batch = h.num_steps*E
    rollouts = args.budget//batch
    slots = rollouts*batch
    updates = rollouts*h.num_epochs*h.num_minibatches
    shape = (args.learners,rollouts,h.num_steps,E)
    def array(key,shape):
        a = np.asarray(logs["agent/"+key])
        require(a.shape==shape and np.isfinite(a).all(),(key,a.shape))
        return a
    packed = getattr(args,"packed",False)
    round_shape = shape[:2]
    if packed:
        require(args.mode=="matched" and args.objects and batch==800,"packed mode")
        require(array("packed/ok",round_shape).all(),"invalid length, reset or reward")
        bits = array("packed/done",round_shape+(batch//8,)).ravel()
        mask = np.unpackbits(bits).view(bool).reshape(shape)
        high = array("packed/hi",round_shape).astype(np.float64)
        low = array("packed/lo",round_shape).astype(np.float64)
        totals = (high*8192+low)/(2**27)
    else:
        mask = array("train/done_mask",shape).astype(bool)
        raw_return = array("train/returns",shape)
        t = array("train/lengths",shape)
        bits = np.packbits(mask,axis=None)
        totals = np.where(mask,raw_return,0.).sum(axis=(2,3),dtype=np.float64)
    frames = array("train/frames",round_shape)
    steps = array("train/updates",round_shape)
    require((frames==np.arange(1,rollouts+1)*batch).all(),"rollout count")
    require((steps==np.arange(1,rollouts+1)*h.num_epochs*h.num_minibatches).all(),"step count")
    require((np.asarray(state.frames)==slots).all(),"frames")
    require((np.asarray(state.step)==updates).all(),"optimizer steps")
    require((np.asarray(state.epoch)==rollouts*h.num_epochs).all(),"epochs")

    payload = dict(done_bits=bits,completed=mask.sum(axis=(2,3)),return_sum=totals)
    for name in logs:
        if name.startswith("agent/diagnostics/"):
            payload[name.split("/")[-1]] = array(name[6:],round_shape)
    # In stock NAVIX, done in slot i consumes a reset at i+1 if present,
    # including across PPO rollouts. The last done is NOT subtracted.
    flat = mask.reshape(args.learners,-1,E)
    if not packed:
        times = t.reshape(flat.shape)
        require((times[:,0]==0).all(),"initial time")
    deferred = args.mode=="stock"
    if deferred:
        require(not agent.env.disable_autoreset,"unexpected reset semantics")
        require(not (flat[:,1:]&flat[:,:-1]).any(),"done on reset")
        ignored = flat[:,:-1].sum(axis=(1,2))
        require((times[:,1:][flat[:,:-1]]>0).all(),"no terminal observation")
        require((times[:,2:][flat[:,:-2]]==0).all(),"missing stock reset")
    else:
        if not packed:
            require(np.array_equal(times[:,1:]==0,flat[:,:-1]),"autoreset")
        ignored = np.zeros(args.learners,np.int64)
        lane = np.asarray(state.env_state.state)
        require((lane[...,0]==np.arange(args.seed,args.seed+args.learners)[:,None]).all(),"mixed seed")
        require((lane[...,1]==np.arange(E)).all(),"mixed lane")
        require((lane[...,2]==flat.sum(axis=1)).all(),"episode count")
        require((lane[...,3]==slots//E).all(),"decision count")
        payload["weights"] = np.asarray(state.params["params"])
        require(payload["weights"].shape==(args.learners,agent.env.engine.spec.params),"model shape")
    leaves = [np.asarray(x) for x in jax.tree.leaves(state.params)]
    require(all(np.isfinite(a).all() for a in leaves),"nonfinite parameters")
    require(all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(state.opt_state)),
            "nonfinite optimizer")
    completed = payload["completed"].sum(axis=1)
    total = payload["return_sum"].sum(axis=1)
    decisions = slots-ignored
    details = dict(rollouts=rollouts,slots_per_learner=slots,reset_slots=ignored.tolist(),
                   decisions=decisions.tolist(),steps=int(decisions.sum()),
                   mask_shape=list(shape),optimizer_updates=updates*args.learners,
                   episodes=completed.tolist(),return_sum=total.tolist(),
                   parameter_sha256=[digest(x) for x in leaves],done_sha256=digest(mask),
                   stored_parameters=sum(x.size for x in leaves)//args.learners)
    return payload,details


def execute(args):
    pin = check_pin()
    ids = list(range(args.seed,args.seed+args.learners))
    keys = key_set(ids)
    agent = stock(args.task,args.budget) if args.mode=="stock" else matched(args.task,ids,keys,args.budget,args.objects)
    packed = getattr(args,"packed",False)
    if packed:
        require(args.objects and args.mode=="matched","expected matched objects")
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"controls"))
        from packed import compress
        from xla_memory import bytes_for
        agent = compress(agent)
    jax.block_until_ready(keys)
    env = agent.env
    before = now()
    lowered = jax.jit(jax.vmap(agent.train)).lower(keys)
    lowered_at = now()
    executable = lowered.compile()
    compiled = now()
    if packed:
        plan = bytes_for(executable)
        require(0 < plan["compiler_bytes"] <= 4_000_000_000,"unsafe compiler memory estimate")
    start = now()
    state,logs = jax.block_until_ready(executable(keys))
    finish = now()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    memory = [device.memory_stats() for device in jax.devices()]
    payload,metrics = extract(agent,args,state,logs)
    h = agent.hparams
    meta = dict(engine=args.mode,task=args.task,seeds=ids,budget=args.budget,navix=pin,
                python=sys.version.split()[0],jax=jax.__version__,jaxlib=jaxlib.__version__,
                precision=jax.config.jax_default_matmul_precision,
                devices=list(map(str,jax.devices())),platform=jax.default_backend(),
                backend_env=os.environ.get("JAX_PLATFORMS"),memory=memory,
                gamma=env.gamma,config=asdict(h),envs=E*args.learners,
                peak_rss=peak,begin_ns=BEGIN,train_start_ns=start,train_end_ns=finish,
                import_s=(IMPORTED-BEGIN)*1e-9,setup_s=(before-IMPORTED)*1e-9,
                lower_s=(lowered_at-before)*1e-9,xla_s=(compiled-lowered_at)*1e-9,
                compile_s=(compiled-before)*1e-9,train_s=(finish-start)*1e-9,**metrics)
    if packed:
        meta["packed_logs"] = plan
        meta["packed_logs"]["version"] = 1
    if args.mode=="stock":
        meta.update(name=NAMES[args.task],max_steps=env.max_steps,actions=len(env.action_set),
                    input_shape=env.observation_space.shape)
    if args.objects:
        meta["object_features"] = True
    payload.update(seeds=np.array(ids,np.uint32))
    with args.output.open("xb") as file:
        # Parent handles the compression, outside the trainer process.
        np.savez(file,**payload)
    meta["export_validate_s"] = (now()-finish)*1e-9
    if packed:
        meta["export_peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    if args.warm:
        del state,logs
        warm = now()
        state,logs = jax.block_until_ready(executable(keys))
        end = now()
        _,again = extract(agent,args,state,logs)
        require(again==metrics,"warm replay differs")
        meta.update(warm_train_s=(end-warm)*1e-9,warm_match=True)
    return meta


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("matched","stock"))
    parser.add_argument("task",type=int,choices=NAMES)
    parser.add_argument("learners",type=int)
    parser.add_argument("seed",type=int)
    parser.add_argument("budget",type=int)
    parser.add_argument("output",type=Path)
    parser.add_argument("--warm",action="store_true")
    parser.add_argument("--objects",action="store_true")
    parser.add_argument("--packed",action="store_true",help="Validate and pack completed full-board rollout logs")
    options = parser.parse_args()
    if options.objects and options.mode=="stock":
        parser.error("Object features require the matched control")
    if not 1<=options.learners<=1024 or not 1<=options.seed<2**32-options.learners:
        parser.error("unsupported learner or seed range")
    print(json.dumps(execute(options),allow_nan=False,separators=(",",":"),sort_keys=True))
