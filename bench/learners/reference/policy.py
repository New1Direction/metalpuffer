"""Inference from public Gymnasium observations on the 16 registered recipes.

No MetalPuffer simulator, compiled trainer or native environment library
is used here. The exported matrices and the declared recipe determine
the network. The controller never receives the original action tape.
"""
from functools import lru_cache

import numpy as np

from games import TASKS, insist, oracle


def make_env(task):
    from minigrid.wrappers import FullyObsWrapper
    env = oracle(task)
    return env if task==10 else FullyObsWrapper(env)


def draw(seed,lane,t):
    """The scalar evaluation stream. The address counts decisions within this game."""
    x,y = t,lane+(1<<28)
    for _ in range(10):
        hi,lo = divmod(0xd256d193*x,2**32)
        x,y = (hi^y^seed)&0xffffffff,lo
        seed += 0x9e3779b9
    return (x>>8)/(2**24)


def arguments(task,mission):
    """Read variable parts from the agent-visible English instruction."""
    from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
    def token(pair):
        color,what = pair
        return OBJECT_TO_IDX[what]+16*COLOR_TO_IDX[color]
    words = mission.split()
    if task in (5,15):
        insist(words[:-2]==["pick","up","the"],"mission",mission)
        return token(words[-2:]),0,0
    if task==12:
        prefixes = ["get a","go get a","fetch a","go fetch a","you must fetch a"]
        return token(words[-2:]),0,prefixes.index(" ".join(words[:-2]))
    if task==13:
        insist(words[:2]==["put","the"] and words[4:6]==["near","the"],"mission",mission)
        return token(words[2:4]),token(words[6:8]),0
    return 0,0,0


def scalar(k,c,s):
    return (-1.,0.,-.75,.125+c/64,.25-.375*s+c/64,.625+c/64,.5+c/64,
            .75+c/64,1.,-.625,.875+s/64)[k]


LOOKUP = np.array([[[scalar(k,c,s) for s in range(4)] for c in range(6)]
                   for k in range(11)],np.float32)
DIRECTIONS = ((1,0),(0,1),(-1,0),(0,-1))
OBJECTS = {4:1,5:2,6:3,7:4,8:0,9:5}


@lru_cache(maxsize=16384)
def patch(w,h,x,y,dx,dy):
    """Indices for the 5×5 agent-relative patch inside the supplied image."""
    target = []
    source = []
    for i in range(25):
        f,r = 3-i//5,i%5-2
        u,v = x+dx*f-dy*r,y+dy*f+dx*r
        if 0<=u<w and 0<=v<h:
            target.append(12+i)
            source.append(u+w*v)
    return np.array(target),np.array(source),(x+dx)+w*(y+dy)


class Inputs:
    def __init__(self,task,config,mission):
        self.task = task
        self.cfg = config
        self.public = arguments(task,mission)
        self.first = np.zeros(6,np.float32)
        self.last = self.first.copy()
        self.count = self.first.copy()
        self.front = self.held = None

    def context(self,x):
        visible = x[48:84].reshape(6,6).astype(np.float16).astype(np.float32)
        freq = self.count/max(1,self.count.sum())
        x[-32:-2] = np.concatenate([self.first,freq,self.first@visible,self.last@visible,freq@visible])
        seen = (visible[:,4]>0).astype(np.float32)
        if seen.any():
            if not self.first.any():
                self.first = seen
            self.last = seen
            self.count += seen

    def items(self,x,kind,color,action):
        portable = kind in (5,6,7)
        if self.front:
            if action==3 and self.front[0] in (5,6,7) and kind==1:
                self.held = self.front
            elif action==4 and self.front[0]==1 and portable:
                self.held = None
        x[160+int(bool(self.held))] = 1
        if self.held:
            x[162+self.held[0]-5] = 1
            x[165+self.held[1]] = 1
        x[171] = portable and self.held is None
        x[172] = bool(self.held) and kind==1
        x[173] = self.held==(5,color) and kind==4
        self.front = (kind,color)

    def read(self,obs,previous_action):
        angle = int(obs["direction"])
        w,h,_ = obs["image"].shape
        picture = obs["image"].transpose(1,0,2).reshape(-1,3)
        x = np.zeros(self.cfg["inputs"],np.float32)
        x[angle] = 1
        a,b,phrase = self.public
        x[4:9] = [a%16/8,a//16/5,b%16/8,b//16/5,phrase/4]
        objects = np.flatnonzero(picture[:,0]>=4)
        if self.cfg["obs"]==0:
            # FullyObsWrapper puts the agent in its own cell.
            player, = np.flatnonzero(picture[:,0]==10)
            y0,x0 = divmod(int(player),w)
            dx,dy = DIRECTIONS[angle]
            x[9:11] = np.float32([2*x0/(w-1),2*y0/(h-1)])-1
        else:
            x0,y0,dx,dy = 3,6,0,-1
        target,source,forward = patch(w,h,x0,y0,dx,dy)
        part = picture[source]
        x[target] = LOOKUP[part[:,0],part[:,1],part[:,2]]
        front,color,state = map(int,picture[forward])
        x[37+front] = 1
        detailed = self.cfg["encoder"]==2
        if detailed:
            x[150+color] = 1
            if front==4:
                x[156+state] = 1
        nearest = {}
        for index in objects:
            kind,c,s = map(int,picture[index])
            if kind==10:
                continue
            v,u = divmod(int(index),w)
            f = dx*(u-x0)+dy*(v-y0)
            r = dx*(v-y0)-dy*(u-x0)
            distance = 1+abs(f)+abs(r)
            value = kind+16*c+128*s
            slots = [OBJECTS[kind]]
            if value==a:
                slots.append(6)
            if value==b:
                slots.append(7)
            if detailed and kind==4:
                slots.extend([8+c,14+s])
            for j in slots:
                if distance<nearest.get(j,1000):
                    nearest[j] = distance
                    x[48+6*j:54+6*j] = [f/distance,r/distance,(f>0)-(f<0),(r>0)-(r<0),
                                        1/distance,LOOKUP[kind,c,s]]
        if self.cfg["history"]:
            self.context(x)
        if self.cfg["item_memory"]:
            self.items(x,front,color,previous_action)
        return x


def half(x):
    return np.asarray(x,np.float16).astype(np.float64)


class Policy:
    """Use FP16 storage boundaries and independent FP64 arithmetic."""
    def __init__(self,cfg,master):
        insist(cfg["arch"] in ("mlp","mingru") and cfg["layers"]==1 and cfg["fp16"] and
               cfg["encoder"] in (1,2) and cfg["obs"] in (0,1),"unsupported recipe")
        insist(len(master)==cfg["storage_parameters"] and np.isfinite(master).all(),"weights")
        self.hidden = h = cfg["hidden"]
        self.actions = cfg["actions"]
        shapes = [(h,cfg["inputs"])]
        self.rec = cfg["arch"]=="mingru"
        if self.rec:
            shapes.append((3*h,h))
        shapes.append((8,h))
        self.layers = []
        cursor = 0
        for output,width in shapes:
            n = output*width
            w = half(master[cursor:cursor+n]).reshape(output,width)
            cursor += n
            bias = master[cursor:cursor+output].astype(np.float64)
            cursor += output
            self.layers.append((w,bias))
        insist(cursor==len(master),"layout")

    def distribution(self,raw,state):
        w,b = self.layers[0]
        x = half(np.tanh(w@half(raw)+b))
        if self.rec:
            w,b = self.layers[1]
            g,c,h = np.split(w@x+b,3)
            state = state+(np.tanh(c)-state)/(1+np.exp(-g))
            x = half(x+(state-x)/(1+np.exp(-h)))
        w,b = self.layers[-1]
        logits = (w@x+b)[:self.actions]
        p = np.exp(logits-logits.max())
        return p/p.sum(),state


def play(env,task,config,policy,seed,lane,stop_at=None):
    key = seed*(2**32)+(1<<31)+lane*(2**23)
    obs,_ = env.reset(seed=key)
    inputs = Inputs(task,config,obs["mission"])
    hidden = np.zeros(policy.hidden)
    tape = []
    previous = None
    while True:
        t = len(tape)
        u = draw(seed,lane,t)
        probabilities,hidden = policy.distribution(inputs.read(obs,previous),hidden)
        cdf = np.cumsum(probabilities)
        previous = int(cdf[:-1].searchsorted(u,side="right"))
        if stop_at==t:
            return dict(decision=t+1,u=u,cdf=cdf.tolist(),cpu=previous)
        tape.append(str(previous))
        obs,reward,terminated,truncated,_ = env.step(previous)
        if terminated or truncated:
            break
        insist(reward==0,"early reward",TASKS[task],seed,lane,t)
    return dict(seed=seed,episode=lane,actions="".join(tape),steps=len(tape),
                reward=float(np.float32(reward)),terminated=bool(terminated),truncated=bool(truncated))
