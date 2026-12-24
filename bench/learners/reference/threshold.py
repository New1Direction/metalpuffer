"""Measure the first differing samples without touching any training source."""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

from games import BASE, FILE, LABELS, N, GAMES, TASKS, flags, seeds, insist, read
from policy import make_env, Policy, Inputs, half, draw
from rescore import load_models, tape, sha, DEFAULT

ROOT = BASE.parents[1]
HERE = BASE/"reference"
HOOK = "if (Eval) tape[z*forwardSpec(p).limit+t] = uchar(action);"


def prepare(directory):
    """Work in a separate source tree. Only the evaluation kernel gets a probe."""
    for name in ("envs/minigrid","src/learners","shaders/learners"):
        d = directory/name
        d.mkdir(parents=True)
        for f in (ROOT/name).iterdir():
            if f.suffix in (".metal",".h"):
                shutil.copyfile(f,d/f.name)
    f = directory/"shaders/learners/rollout.metal"
    body = f.read_text()
    insist(body.count(HOOK)==1,"missing or ambiguous probe point")
    f.write_text(body.replace(HOOK,HOOK+"\n"+(HERE/"threshold.metal").read_text()))
    return sha(f.read_bytes())


def read_input(t,seed,lane,actions,k,cfg):
    env = make_env(t)
    obs,_ = env.reset(seed=(seed<<32)+(1<<31)+(lane<<23))
    inputs = Inputs(t,cfg,obs["mission"])
    previous = None
    for a in actions[:k]:
        inputs.read(obs,previous)
        previous = int(a)
        obs,r,term,trunc,_ = env.step(previous)
        insist(not (r or term or trunc),"earlier end")
    x = half(inputs.read(obs,previous))
    env.close()
    return x


def check_games(stream,task,item,data):
    """Require agreement with every complete uninstrumented evaluation."""
    count = actions = 0
    target = None
    with stream:
        packet = stream.read(4*4+151*4)
        for r in read(tape(data/"farama-actions",task)):
            if r.get("type")!="game":
                continue
            i,e = divmod(count,GAMES)
            insist(r["seed"]==seeds(task)[i] and r["episode"]==e,"game order",i,e)
            raw = stream.read(16)
            insist(raw==struct.pack("<fiii",r["reward"],r["steps"],r["result"],0),
                   "diagnostic changed score",task,i,e)
            moves = stream.read(r["steps"])
            insist(moves==bytes(map(int,r["actions"])),"diagnostic changed actions",task,i,e)
            if item["seed"]==r["seed"] and item["lane"]==e:
                target = r["actions"]
            actions += len(moves)
            count += 1
        insist(count==N*GAMES and not stream.read(1) and target,"missing games")
    return packet,count,actions,target


def action(u,cdf):
    return int(np.searchsorted(cdf[:-1],u,side="right"))


def softmax(logits):
    p = np.exp(logits-logits.max())
    return p/p.sum()


def analyze(task,item,cfg,w,packet,count,actions,target):
    seed,lane,k = item["seed"],item["lane"],item["at"]-1
    slot = seeds(task).index(seed)
    insist(struct.unpack_from("<4I",packet)==(slot,lane,k,1),"capture index")
    values = np.frombuffer(packet,dtype="<f4",offset=16)
    insist(len(values)==151 and np.isfinite(values).all(),"diagnostic size")
    u,chosen = map(float,values[:2])
    x,h,y,p,cdf = np.split(values[2:],[96,128,135,142])
    insist(item["u"]==draw(seed,lane,k)==u and
           item["metal"]==int(target[k])==chosen==action(u,cdf),"Metal sample")
    insist(np.array_equal(cdf,np.cumsum(p,dtype=np.float32)),"FP32 categorical sum")
    raw = read_input(task,seed,lane,target,k,cfg)
    insist(np.array_equal(x,raw),"input difference",task,seed,lane,k)
    policy = Policy(cfg,w[slot])
    (encoder,b0),(head,b1) = policy.layers
    hidden = half(np.tanh(encoder@raw+b0))
    logits = (head@hidden+b1)[:7]
    cpu_prob = softmax(logits)
    cpu_cdf = np.cumsum(cpu_prob)
    insist(np.max(np.abs(cpu_cdf-item["cdf"]))<=1.e-12 and
           action(u,cpu_cdf)==item["cpu"],"CPU sample")
    # Hold each Metal intermediate fixed, evaluating the downstream
    # operations in high precision. These are explanatory counterfactuals.
    replay = {
        "metal_hidden": np.cumsum(softmax((head@h.astype(np.float64)+b1)[:7])),
        "metal_logits": np.cumsum(softmax(y.astype(np.float64))),
        "metal_probabilities": np.cumsum(p,dtype=np.float64),
    }
    j = min(item["cpu"],item["metal"])
    def err(v,a):
        return float(np.max(np.abs(v.astype(np.float64)-a)))
    return dict(task=task,seed=seed,lane=lane,decision=k+1,u=u,actions=actions,games=count,
                input=x.tolist(),cpu_hidden=hidden.tolist(),metal_hidden=h.tolist(),
                cpu_logits=logits.tolist(),metal_logits=y.tolist(),cpu_probabilities=cpu_prob.tolist(),
                metal_probabilities=p.tolist(),cpu_cdf=cpu_cdf.tolist(),metal_cdf=cdf.tolist(),
                cpu_action=item["cpu"],metal_action=item["metal"],boundary_index=j,
                max_hidden_error=err(h,hidden),max_logit_error=err(y,logits),
                max_probability_error=err(p,cpu_prob),max_cdf_error=err(cdf,cpu_cdf),
                counterfactuals={name:dict(cdf=v.tolist(),action=action(u,v)) for name,v in replay.items()})


def run(binary,t,item,data):
    cfg,w = load_models(data/"masters",t)
    seed = item["seed"]
    slot = seeds(t).index(seed)
    args = flags(json.loads(FILE.read_text()),t,seeds(t)[0],N)+["--mode","eval","--trace-eval","--jsonl","-"]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        shader = prepare(d)
        with (d/"masters.bin").open("xb") as f:
            f.write(struct.pack("<III",slot,item["lane"],item["at"]-1))
            f.write(w.tobytes())
        subprocess.run([binary,*map(str,args)],check=True,cwd=d,timeout=180)
        f = d/"observed.bin"
        record = analyze(t,item,cfg,w,*check_games(f.open("rb"),t,item,data))
        record.update(rollout_sha256=shader,record_sha256=sha(f.read_bytes()))
    return record



def report(records):
    from tables import table,row
    games = sum(r["games"] for r in records)
    actions = sum(r["actions"] for r in records)
    text = ["# Sampling differences in the independent CPU audit","",
            f"The [CPU evaluation](PRECISION.md) found {len(records)} games with "
            "different decisions. This diagnostic captured the first differing "
            "decision in each. The instrumented Metal replay reproduced "
            f"all **{games:,} action tapes** ({actions:,} decisions) and every "
            "score record from the corresponding uninstrumented populations.","",
            "The [probe](reference/threshold.mm) loads all 512 archived models "
            "for the task. The [driver](reference/threshold.py) makes a temporary "
            "copy of the Metal sources and inserts [recording instructions](reference/threshold.metal) "
            "after the original draw and action write. The probe writes one extra "
            "packet in its own buffer area. It never changes a draw, input, "
            "parameter or game. There is no timing claim for this run.","",
            "## At the decision boundary","",
            "Steps are one-based. Lanes and actions are zero-based. Both implementations "
            "choose the first action whose cumulative probability exceeds the same "
            "draw. The boundary is the inclusive prefix of probabilities through the "
            "lower of the two chosen actions. Equality goes to the next action. "
            "All 96 input features agreed exactly at each captured step.",""]
    text += table("Task|Seed|Lane|Step|Draw|Metal boundary|CPU boundary|Metal action|CPU action")
    for r in records:
        j = r["boundary_index"]
        text.append(row(LABELS[r["task"]],r["seed"],r["lane"],r["decision"],
                        f'{r["u"]:.13f}',f'{r["metal_cdf"][j]:.13f}',f'{r["cpu_cdf"][j]:.13f}',
                        r["metal_action"],r["cpu_action"]))
    text += ["","Maximum absolute errors across each recorded vector follow. "
             "The last three columns show the selected action when one Metal "
             "intermediate is held fixed and only the remaining operations "
             "are performed in binary64. These checks locate the rounding "
             "sensitivity within the computation. They do not identify a single "
             "hardware instruction as the cause.",""]
    text += table("Task|Hidden error|Logit error|Probability error|CDF error|From Metal hidden|From Metal logits|From Metal probabilities")
    for r in records:
        text.append(row(LABELS[r["task"]],*[f'{r["max_"+k+"_error"]:.3g}' for k in
                                            ("hidden","logit","probability","cdf")],
                        *[r["counterfactuals"]["metal_"+k]["action"] for k in ("hidden","logits","probabilities")]))
    text += ["","## Reproduction","",
            "The [replay instructions](EVIDENCE.md#game-and-inference-replay) generate new action records, model exports, CPU scores and rounding diagnostics. These raw files are omitted.",""]
    return "\n".join(text)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path)
    p.add_argument("json",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--data",type=Path,default=DEFAULT,help="Directory with precision.json, masters/ and farama-actions/")
    args = p.parse_args()
    observations = json.loads((args.data/"precision.json").read_text())
    cases = [run(args.binary.resolve(),t,r,args.data) for t,key in enumerate(TASKS) for r in observations[key]]
    insist(cases,"expected archived differences")
    with args.json.open("x") as f:
        json.dump(cases,f,sort_keys=True,indent=1,allow_nan=False)
        f.write("\n")
    with args.report.open("x") as f:
        f.write(report(cases))
    print("PASS",len(cases),"first differences,",sum(r["games"] for r in cases),"games")
