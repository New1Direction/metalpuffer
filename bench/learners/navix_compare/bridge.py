"""Stable bridge surface for the CPU Farama adapter and common scorer.

Each leading dimension can be either a vmap or an environment axis.
All state is passed explicitly, including episode and decision counters.
"""
import ctypes as C
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = {
    1: "Navix-Empty-8x8-v0", 3: "Navix-DoorKey-8x8-v0",
    4: "Navix-FourRooms-v0", 5: "Navix-KeyCorridorS3R3-v0",
    8: "Navix-Dynamic-Obstacles-8x8-v0", 6: "Navix-SimpleCrossingS9N1-v0",
}
PIN = "d69e51506e2753d37eadcb46970d55710eeed4f0"
D = H = 64
E, T, PASSES = 16, 50, 2
EPISODES = 100
PARAMS = H*(D+1)+(H+8)*(H+1)
RATE = .0025


@dataclass(frozen=True)
class Policy:
    inputs: int = D
    hidden: int = H
    layers: int = 2
    lr: float = RATE
    entropy: float = .01
    vf: float = .5
    normalize: bool = True
    zero_value: bool = False
    gains: str = ""

    @property
    def params(self):
        h = self.hidden
        return h*(self.inputs+1)+((self.layers-1)*h+8)*(h+1)

    @property
    def objects(self):
        return self.inputs==176


def architecture(task,objects=False):
    if not objects:
        return Policy()
    # The additional full-board control is fixed by controls/PLAN.md.
    lr = {1:.003,3:.005,4:.012,5:.0035,8:.008,6:.006}[task]
    gains = {3:"3.2,4,1,4",5:"5,3,4,5"}.get(task,"")
    return Policy(176,32,1,lr,{8:.1,5:0.}.get(task,.01),.05 if task==8 else .5,
                  task!=5,task in (3,4,5,6),gains)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ptr(a):
    return None if a is None else a.ctypes.data


def checked(rc):
    if rc:
        raise RuntimeError(f"CPU bridge returned {rc}")


def leading(x, width):
    if x.ndim < 1 or x.shape[-1]!=width or not x.size:
        raise ValueError((x.shape,width))
    return x.shape[:-1]


def require(x, shape):
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError(f"Expected finite {shape}, got {x.shape}")
    return x


class Engine:
    def __init__(self, task, objects=False):
        if task not in NAMES:
            raise ValueError(task)
        self.task = task
        self.spec = architecture(task,objects)
        name = "objects.so" if objects else "minigrid.so"
        lib = self.lib = C.CDLL(str(HERE/"build"/name))
        for k,integers,pointers in [("words",0,0),("size",0,0),("actions",1,0),
                                    ("weights",2,2),("advance",2,7),("forward",1,3),
                                    ("choices",3,3),("evaluate",3,5)]:
            function = getattr(lib,"mgx_"+k)
            function.argtypes = [C.c_int]*integers+[C.c_void_p]*pointers
            function.restype = C.c_int
        self.words = lib.mgx_words()
        self.actions = lib.mgx_actions(task)
        if self.actions!=(3 if task==8 else 7) or lib.mgx_size()!=self.spec.params:
            raise RuntimeError("Bridge geometry mismatch")

    def weights(self,seeds):
        ids = np.asarray(seeds,dtype=np.uint32,order="C")
        out = np.empty((*ids.shape,self.spec.params),np.float32)
        checked(self.lib.mgx_weights(self.task,ids.size,ptr(ids),ptr(out)))
        return out

    def advance(self,state,action=None):
        state = np.asarray(state,dtype=np.uint32,order="C")
        shape = leading(state,self.words if action is not None else 2)
        if action is not None:
            action = np.asarray(action,dtype=np.int32,order="C")
            if action.shape!=shape:
                raise ValueError("Action geometry mismatch")
        out = np.empty((*shape,self.words),np.uint32)
        x = np.empty((*shape,self.spec.inputs),np.float32)
        t = np.empty(shape,np.int32)
        reward = np.empty(shape,np.float32)
        flags = np.empty(shape,np.int32)
        checked(self.lib.mgx_advance(self.task,t.size,ptr(state),ptr(action),ptr(out),
                                     ptr(x),ptr(t),ptr(reward),ptr(flags)))
        return out,x,t,reward,flags

    def forward(self,w,x):
        w = require(np.asarray(w,dtype=np.float32,order="C"),(self.spec.params,))
        x = np.asarray(x,dtype=np.float32,order="C")
        shape = leading(x,self.spec.inputs)
        y = np.empty((*shape,8),np.float32)
        checked(self.lib.mgx_forward(x.size//self.spec.inputs,ptr(w),ptr(x),ptr(y)))
        return require(y,(*shape,8))

    def choices(self,seed,heads):
        y = np.asarray(heads,dtype=np.float32,order="C")
        shape = leading(y,8)
        if len(shape)!=2 or not np.isfinite(y).all():
            raise ValueError("Expected a finite (ticks,lanes,8) tensor")
        out = np.empty(shape,np.int32)
        seeds = np.full(shape,seed,np.uint32)
        checked(self.lib.mgx_choices(self.task,out.size,shape[1],ptr(seeds),ptr(y),ptr(out)))
        return out

    def games(self,seeds,weights,episodes=EPISODES):
        ids = np.asarray(seeds,dtype=np.uint32,order="C")
        w = require(np.asarray(weights,dtype=np.float32,order="C"),(len(ids),self.spec.params))
        shape = (ids.size,episodes)
        if ids.ndim!=1 or len(np.unique(ids))!=len(ids) or not 1<=episodes<=256:
            raise ValueError("Invalid episode or seed specification")
        reward = np.empty(shape,np.float32)
        ends = np.empty(shape,np.int32)
        steps = np.empty(shape,np.int32)
        checked(self.lib.mgx_evaluate(self.task,len(ids),episodes,ptr(ids),ptr(w),
                                      ptr(reward),ptr(ends),ptr(steps)))
        if not np.isin(ends,[1,2,3]).all() or not (steps>0).all():
            raise ValueError("Incomplete episodes")
        return dict(reward=require(reward,shape),flags=ends,steps=steps)


def metal_options(task,ids,budget,objects=False):
    import sys
    sys.path.insert(0,str(HERE.parent))
    try:
        from campaign import TASKS
    finally:
        sys.path.pop(0)
    if task not in NAMES or budget%(T*E):
        raise ValueError((task,budget))
    if list(ids)!=list(range(int(ids[0]),int(ids[0])+len(ids))):
        raise ValueError("Expected consecutive paired seeds")
    m = architecture(task,objects)
    extra = ["--item-memory"] if objects else []
    if m.zero_value:
        extra += ["--zero-value-head"]
    if not m.normalize:
        extra += ["--no-normalize"]
    if m.gains:
        extra += ["--interaction-gains",m.gains]
    return ["--env","minigrid-"+TASKS[task],"--learners",len(ids),"--seed",int(ids[0]),
            "--envs-per-learner",E,"--steps-per-learner",budget,"--horizon",T,
            "--epochs",PASSES,"--minibatches",1,"--arch","mlp","--hidden",m.hidden,"--layers",m.layers,
            "--fp32","--obs","full" if objects else "first-person",
            "--encoder","objects" if objects else "compact","--optimizer","adamw",*extra,
            "--clip",.2,"--lr",m.lr,"--weight-decay",0,"--gamma",1,"--gae-lambda",.95,
            "--value-coef",m.vf,"--entropy",m.entropy,"--max-grad-norm",.5,"--eps",1e-5,
            "--refresh-gae","--eval-episodes",0]
