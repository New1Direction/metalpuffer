#!/usr/bin/env python3
"""Float64 PPO/BPTT reference, independent of the Metal kernel headers."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RECORD = np.dtype([(k,"<f4") for k in ("reward","logp","value","adv","target")] +
                  [(k,"<i4") for k in ("action","first","end")])
COEFS = [(4.0848,-6.8946,2.9270),(3.9505,-6.3029,2.6377),(3.7418,-5.5913,2.3037),
         (2.8769,-3.1427,1.2046),(2.8366,-3.0525,1.2012)]
# Absolute bounds on max elementwise error vs float64. Mixed precision
# rounds the stored feature, activation, weight and derivative operands.
LIMITS = {
    "fp32": dict(value=5e-6, logp=5e-6, adv=1e-5, target=1e-5, head=2e-5,
                 gradient=3e-5, weights=5e-5, momentum=1e-5, variance=1e-6, hidden=5e-6),
    "fp16": dict(value=.002, logp=.002, adv=.003, target=.003, head=.005,
                 gradient=.002, weights=.003, momentum=.001, variance=5e-5, hidden=.002)
}


class Model:
    def __init__(self, cfg):
        h, d = cfg["hidden"], cfg["inputs"]
        self.h = h
        self.n = cfg["layers"]+int(cfg["arch"] == "mingru")
        self.rec = cfg["arch"] == "mingru"
        self.shapes = [(h,d)]+[(h*(3 if self.rec else 1),h)]*(self.n-1)+[(8,h)]
        self.a = cfg["actions"]
        self.half = cfg["fp16"]

    def layers(self, w):
        off = 0
        for m, k in self.shapes:
            mat = w[off:off+m*k].reshape(m,k)
            off += m*k
            yield mat, w[off:off+m]
            off += m
        assert off == len(w)

    def store(self, x):
        return x.astype(np.float16).astype(np.float64) if self.half else x

    def forward(self, w, x, first):
        layers = list(self.layers(w))
        self.tape = []
        for i, (mat,bias) in enumerate(layers):
            z = x @ self.store(mat).T + bias
            if i == self.n:
                self.tape.append((x, None))
                return z
            if not self.rec or i == 0:
                y = self.store(np.tanh(z))
                self.tape.append((x,y))
            else:
                gate, candidate, bypass = np.split(z,3,axis=2)
                gate = 1/(1+np.exp(-gate))
                candidate = np.tanh(candidate)
                bypass = 1/(1+np.exp(-bypass))
                old, hidden = np.zeros_like(x), np.zeros_like(x)
                for t in range(len(x)):
                    if t:
                        old[t] = np.where(first[t,:,None],0.,hidden[t-1])
                    hidden[t] = old[t]+gate[t]*(candidate[t]-old[t])
                y = self.store(x+bypass*(hidden-x))
                self.tape.append((x,gate,candidate,bypass,old,hidden,first))
            x = y

    def backward(self, w, dout, count):
        out = np.zeros_like(w)
        layers, grads = list(self.layers(w)), list(self.layers(out))
        for i in range(self.n,-1,-1):
            x = self.tape[i][0]
            skip = 0.
            if i == self.n:
                dz = dout
            elif not self.rec or i == 0:
                dz = dout*(1-self.tape[i][1]**2)
            else:
                _, g, c, b, old, h, first = self.tape[i]
                dh = np.zeros_like(g)
                carry = 0.
                for t in reversed(range(len(x))):
                    dh[t] = dout[t]*b[t]+carry
                    carry = np.where(first[t,:,None],0.,dh[t]*(1-g[t]))
                dz = np.concatenate([dh*(c-old)*g*(1-g), dh*g*(1-c*c),
                                     dout*(h-x)*b*(1-b)], axis=2)
                skip = dout*(1-b)
            dz = self.store(dz)
            dm, db = grads[i]
            dm[:] = np.einsum("tej,tek->jk",dz,x)/count
            db[:] = dz.sum(axis=(0,1))/count
            dout = dz @ self.store(layers[i][0])+skip
        return out


def distribution(head, actions, choices):
    z = head[:,:,:choices]
    z = z - z.max(axis=2,keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=2,keepdims=True))
    logp = np.take_along_axis(lp,actions[:,:,None],axis=2)[:,:,0]
    return lp, np.exp(lp), logp


def estimate(values, record, live, hp):
    adv = np.zeros_like(values)
    for t in reversed(range(len(values)-1)):
        gamma = hp["gamma"]*(record["end"][t] == 0)
        adv[t] = np.where(live[t], record["reward"][t]+gamma*values[t+1]-values[t]+
                          gamma*hp["gae_lambda"]*adv[t+1], 0.)
    return adv[:-1]


def loss(head, actions, a, live, old, logp, adv, hp):
    lp, p, selected = distribution(head,actions,a)
    ratio = np.exp(selected-logp)
    z = (adv-adv[live].mean())/(adv[live].std()+1e-8)
    clip = hp["clip"]
    blocked = (ratio*z > np.clip(ratio,1-clip,1+clip)*z)
    d = np.where(blocked,0.,-ratio*z)
    entropy = -(p*lp).sum(axis=2,keepdims=True)
    dy = np.zeros_like(head)
    dy[:,:,:a] = (np.eye(a)[actions]-p)*d[:,:,None]+hp["entropy"]*p*(lp+entropy)
    delta = head[:,:,7]-old
    err = delta-adv
    clipped = np.clip(delta,-clip,clip)-adv
    blocked_value = (abs(delta)>clip) & (clipped**2>err**2)
    dy[:,:,7] = hp["vf"]*np.where(blocked_value,0.,err)
    dy[~live] = 0.
    return dy, int(blocked[live].sum()), int(blocked_value[live].sum())


def apply(model, hp, n, w, m, v, gradient):
    norm = np.linalg.norm(gradient)
    g = gradient*(hp["max_norm"]/(norm+1e-6) if norm > hp["max_norm"] else 1.)
    b1, b2 = hp["beta1"], hp["beta2"]
    mom = (1-b1)*g+b1*m
    var = (1-b2)*g**2+b2*v
    update = mom/(1-b1**n)/(np.sqrt(var/(1-b2**n))+hp["epsilon"])
    if hp["optimizer"] == "muon":
        mats = [list(model.layers(z)) for z in (g,m,mom,var,update)]
        for i in range(model.n):
            grad, old, buf, second, move = [a[i][0] for a in mats]
            buf[:] = grad + hp["momentum"]*old
            second[:] = 0
            x = grad+hp["momentum"]*buf
            rows, cols = x.shape
            if rows > cols:
                x = x.T
            x /= max(1e-7,np.linalg.norm(x))
            for a,b,c in COEFS:
                gram = x@x.T
                x = a*x+(b*gram+c*(gram@gram))@x
            move[:] = np.sqrt(max(1,rows/cols))*(x.T if rows > cols else x)
    return w*(1-hp["lr"]*hp["weight_decay"])-hp["lr"]*update, mom, var


def draw(seed, stream, counter):
    a, b = counter, stream
    for _ in range(10):
        h, lo = divmod(a*0xd256d193,2**32)
        a, b = h ^ b ^ seed, lo
        seed = (seed+0x9e3779b9) % 2**32
    return (a >> 8)/2**24


def check(arch, precision, opt, epochs, root, layers=2, width=16, refresh=False):
    flags = ["--env","minigrid-dynamicobstacles","--obs","first-person","--encoder","compact",
             "--arch",arch,"--hidden",str(width),"--layers",str(layers),"--"+precision,"--optimizer",opt,
             "--seed","151991","--learners","2","--envs-per-learner","5","--horizon","12",
             "--steps-per-learner","57","--epochs",str(epochs),"--max-grad-norm",".08",
             "--lr",".037","--weight-decay",".03","--eps",".002","--clip",".055"]
    if refresh:
        flags.append("--refresh-gae")
    def capture(mode):
        directory = root/mode
        cmd = ["./metalpuffer"]+flags+["--mode",mode,"--dump",str(directory),"--jsonl","-",
                                      "--eval-episodes",str(int(mode=="eval"))]
        rows = subprocess.check_output(cmd,cwd=ROOT,text=True,timeout=60).splitlines()
        return [json.loads(row) for row in rows]
    capture("eval")
    rows = capture("train")
    cfg = rows[0]
    model = Model(cfg)
    def read(name, dtype=np.float32, folder="train"):
        return np.fromfile(root/folder/(name+".bin"),dtype).reshape(2,-1)
    start = read("weights",folder="eval")
    hp = [r["hyper"] for r in rows if r["type"] == "initial"]
    record = read("records",RECORD).reshape(2,13,16)[:,:,:5]
    activations = read("x", np.float16 if model.half else np.float32)
    obs = activations[:,:13*16*cfg["inputs"]].reshape(2,13,16,-1)[:,:,:5].astype(float)
    head = read("heads").reshape(2,13,16,8)[:,:,:5]
    hidden = read("hidden").reshape(2,-1,16,width) if model.rec else None
    measures = {}
    def compare(label, ref, value):
        err = float(np.max(abs(value-ref)))
        assert np.isfinite(err) and err <= LIMITS[precision][label], (arch, precision, opt, epochs, label, err)
        measures[label] = max(measures.get(label,0.), err)
    clipped = value_clipped = resets = 0
    for l, h in enumerate(hp):
        w = start[l].astype(float)
        m, v = np.zeros_like(w), np.zeros_like(w)
        r = record[l]
        first = np.zeros((13,5),bool)
        first[0] = True
        first[1:] = r["end"][:-1] != 0
        live = np.arange(60).reshape(12,5)<57
        assert np.array_equal(first[:-1][live],r["first"][:-1][live])
        resets += int(first[1:-1][live[1:]].sum())
        initial = model.forward(w,obs[l],first)
        old = initial[:-1,:,7]
        if model.rec:
            for i in range(model.n-1):
                final = model.tape[i+1][5][live.sum(axis=0)-1,np.arange(5)]
                compare("hidden",final,hidden[l,i,:5])
        actions = r["action"][:-1]
        _, probs, logp = distribution(initial[:-1],actions,model.a)
        compare("logp",logp[live],r["logp"][:-1][live])
        for t,e in zip(*np.where(live)):
            u = draw(h["seed"],int(e),int(t))
            assert actions[t,e] == np.searchsorted(probs[t,e].cumsum(),u,side="right")
        adv = estimate(initial[:,:,7],r,live,h)
        for j in range(1,epochs+1):
            if refresh and j > 1:
                values = model.forward(w,obs[l],first)[:,:,7]
                old = values[:-1]
                adv = estimate(values,r,live,h)
            pred = model.forward(w,obs[l,:-1],first[:-1])
            dy, pc, vc = loss(pred,actions,model.a,live,old,logp,adv,h)
            clipped += pc
            value_clipped += vc
            gradient = model.backward(w,dy,live.sum())
            w,m,v = apply(model,h,j,w,m,v,gradient)
        compare("value",old[live],r["value"][:-1][live])
        compare("adv",adv[live],r["adv"][:-1][live])
        compare("target",(adv+old)[live],r["target"][:-1][live])
        compare("head",pred[live],head[l,:-1][live])
        compare("gradient",gradient,read("grad")[l])
        compare("weights",w,read("weights")[l])
        compare("momentum",m,read("m")[l])
        compare("variance",v,read("v")[l])
    assert resets > 0
    assert rows[-1]["optimizer_updates"]==2*epochs and rows[-1]["training_decisions"]==114
    if refresh:
        assert value_clipped==0 and clipped>0
        assert next(r["dispatches"] for r in rows if r.get("kernel")=="advantages_and_loss")==epochs
    return dict(arch=arch, layers=layers, width=width, refresh=refresh, precision=precision, optimizer=opt, epochs=epochs, resets=resets,
                clipped=clipped, value_clipped=value_clipped, max_abs=measures)


CASES = [("mlp","fp32","adamw",1),("mlp","fp32","adamw",2),
         ("mingru","fp32","adamw",2),("mlp","fp32","muon",2),
         ("mingru","fp32","muon",2),("mlp","fp16","adamw",2),
         ("mingru","fp16","muon",2),("mingru","fp32","adamw",2,1,32),
         ("mingru","fp16","adamw",2,1,16),
         ("mlp","fp32","adamw",2,2,64,True),
         ("mlp","fp16","adamw",2,1,16,True)]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases",type=int,nargs="*",default=range(len(CASES)))
    args = parser.parse_args()
    reports = []
    for index in args.cases:
        with tempfile.TemporaryDirectory() as d:
            result = check(*CASES[index][:4],Path(d),*CASES[index][4:])
        reports.append(result)
        print(json.dumps(result,sort_keys=True), flush=True)
    if len(args.cases) == len(CASES):
        assert sum(r["clipped"] for r in reports) and sum(r["value_clipped"] for r in reports)
