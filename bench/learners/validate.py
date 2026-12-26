"""Validate raw commands and accounting before deriving any quality metric."""
from collections import defaultdict
import math

from quality import TASKS, POINTS, GAMES


def insist(value, *info):
    if not value:
        raise ValueError(info)


def io_check(r, *, dual_clock=False):
    insist(r["ok"] and r["rc"]==0, r["label"],r.get("stderr"),r.get("failure"))
    insist(r["exit_ns"]>r["launch_ns"],"inverted clock")
    insist(math.isclose(r["process_s"],(r["exit_ns"]-r["launch_ns"])*1e-9),"clock")
    grouped = defaultdict(list)
    for row in r["rows"]:
        grouped[row["type"]].append(row)
        for key,v in row.items():
            if isinstance(v,float):
                insist(math.isfinite(v),"nonfinite value",r["label"],key)
    for k in ("config","ready","summary"):
        insist(len(grouped[k])==1,"missing or duplicate row",k)
    summary = grouped["summary"][0]
    insist(not grouped["failure"] and not summary["faults"],r["label"],"faults")
    outer = r["process_s"]
    if dual_clock:
        insist(r["uptime_clock"]=="mach_absolute_time()", "expected macOS uptime",r["label"])
        outer = (r["uptime_exit_ns"]-r["uptime_launch_ns"])*1.e-9
        insist(outer>0,"inverted uptime")
    insist(outer>=summary["wall_s"]>=summary["train_s"],"time accounting",r["label"])
    if summary["samples"]:
        insist(math.isclose(summary["sps"]*summary["train_s"],summary["samples"]),"rate")
    last = r["launch_ns"]
    for row in grouped["interval"]:
        for k in ("from_ns","done_ns","evaluated_ns","reported_ns"):
            insist(last<=row[k]<=r["exit_ns"],"out of order clock",row)
            last = row[k]
    if dual_clock and grouped["interval"] and "uptime_from_ns" in grouped["interval"][0]:
        # The older archive predates the second pair of native endpoints.
        last = r["uptime_launch_ns"]
        elapsed = 0
        for row in grouped["interval"]:
            a,b = row["uptime_from_ns"],row["uptime_done_ns"]
            insist(last<=a<=b<=r["uptime_exit_ns"],"uptime order",r["label"])
            elapsed += b-a
            last = b
        insist(math.isclose(summary["train_s"],elapsed*1.e-9,abs_tol=.001),"uptime train",r["label"])
    return grouped


def validate(r,task,seq,spec,*,dual_clock=True):
    arm,flags = spec
    expected_cmd = ["./metalpuffer",*map(str,flags),"--jsonl","-"]
    insist(r["arm"]==arm and r["task"]==task and r["sequence"]==seq,"order",arm,seq)
    insist(r["cmd"]==expected_cmd,"changed command",r["cmd"],expected_cmd)
    for key in ("uptime_clock","uptime_launch_ns","uptime_exit_ns"):
        insist((key in r)==dual_clock,"process clock schema",r["label"],key)
    for row in r["rows"]:
        if row["type"]=="interval":
            for key in ("uptime_from_ns","uptime_done_ns"):
                insist((key in row)==dual_clock,"interval clock schema",r["label"],key)
    g = io_check(r,dual_clock=dual_clock)
    c,s = g["config"][0],g["summary"][0]
    n = flags[flags.index("--learners")+1]
    start = flags[flags.index("--seed")+1]
    train = arm in ("population","single")
    insist(c["env"]==TASKS[task] and c["learners"]==n and c["envs"]==16,"wrong geometry")
    insist(c["steps"]==1_000_000 and c["episodes"]==GAMES and c["minibatches"]==1,"budget")
    insist(c["mode"]==("train" if train else "eval") and not c["sequential"],"execution mode")
    insist(not g["ready"][0]["prior_steps"] and not g["ready"][0]["prior_updates"],"warm start")
    insist(c["random_policy"]==(arm=="uniform"),"action law")
    steps = c["steps"]*n if train else 0
    insist(s["samples"]==s["environment_decisions"]==s["training_decisions"]==steps,"step count")
    schedule = []
    if "--epoch-schedule" in flags:
        changes = flags[flags.index("--epoch-schedule")+1]
        schedule = [list(map(int,t.split("="))) for t in changes.split(",")]
    insist(c.get("epoch_schedule",[])==schedule,"epoch schedule")
    if not schedule:
        insist(s["gradient_samples"]==steps*c["epochs"],"gradient count")
    insist(s["peak_footprint"]>0 and s["peak_metal"]>0,"missing memory")
    insist(len(g["initial"])==n,"initial count")
    unique = set()
    initial = {}
    for i,x in enumerate(g["initial"]):
        seed = start+i
        insist(x["learner"]==i and x["hyper"]["seed"]==seed,"seed",i,start)
        initial[seed] = (x["hyper"],x["weight_digest"])
        unique.add(x["weight_digest"])
    insist(len(unique)==n,"duplicate initial weights",arm)
    marks = POINTS if train else (0,)
    for key in ("point","interval"):
        insist([x["steps"] for x in g[key]]==list(marks),"cadence",key)
    insist(len(g["policy"])==n*len(marks),"number of policy records")
    previous = expected_rounds = expected_updates = gradient_samples = 0
    result = {}
    total_eval = 0
    for j,at in enumerate(marks):
        point = g["point"][j]
        batch = g["policy"][j*n:(j+1)*n]
        capacity = 16*c["horizon"]
        rounds = math.ceil((at-previous)/capacity)
        expected_rounds += rounds
        if schedule:
            for pos in range(previous,at,capacity):
                count = max([[0,c["epochs"]]]+[entry for entry in schedule if entry[0]<=pos])[1]
                expected_updates += count
                gradient_samples += count*min(at-pos,capacity)
        else:
            expected_updates += rounds*c["epochs"]
            gradient_samples += (at-previous)*c["epochs"]
        previous = at
        for i,p in enumerate(batch):
            insist((p["learner"],p["seed"],p["steps"])==(i,start+i,at),"unpaired policy",p)
            insist(p["eval_episodes"]==GAMES and not p["faults"],"episode count",p)
            insist(p["eval_steps"]>=GAMES and 0<=p["eval_success"]<=1,"eval",p)
            insist(-1<=p["eval_return"]<=1 and 0<=p["eval_timeouts"]<=GAMES,"score",p)
            insist(p["rollouts"]==expected_rounds and p["updates"]==expected_updates,
                   "PPO update count",p)
            insist(p["train_s"]==point["train_s"] and p["evaluation_s"]==point["evaluation_s"],
                   "policy timestamp",p)
            if not train:
                insist(p["weight_digest"]==initial[p["seed"]][1],"initial policy changed")
            result[(start+i,at)] = p
        games = sum(x["eval_steps"] for x in batch)
        total_eval += games
        insist(point["evaluation_decisions"]==games,"evaluation decisions")
        for label,field in [("mean_return","eval_return"),("mean_success","eval_success")]:
            insist(math.isclose(point[label],sum(x[field] for x in batch)/n,abs_tol=1e-12),
                   "incorrect summary",point)
    insist(s["evaluation_decisions"]==total_eval,"evaluation total")
    insist(s["gradient_samples"]==n*gradient_samples,"total PPO gradient samples")
    insist(s["optimizer_updates"]==s["lifetime_optimizer_updates"]==n*expected_updates,
           "PPO update total")
    insist(math.isclose(s["success"],point["mean_success"],abs_tol=1e-12) and
           math.isclose(s["mean_return"],point["mean_return"],abs_tol=1e-12),"final score")
    return g,initial,result
