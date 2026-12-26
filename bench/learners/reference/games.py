"""Recover all final action tapes and replay them in the pinned Farama games.

The independent oracle never calls the C++ or Metal step functions. Training
and the separate traced evaluation are excluded from performance evidence.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from campaign import TASKS, metadata, emit, run, output, read
from quality import GAMES, N, MARKS, FILE, flags, seeds
from tables import row, table, LABELS, pct
from validate import insist, io_check


PIN = "08893dfd47d358fe3395bd4fd3009bb40694828f"
REGISTRY = (
    "Empty-5x5","Empty-8x8","Empty-16x16","DoorKey-8x8","FourRooms","KeyCorridorS3R3",
    "SimpleCrossingS9N1","LavaGapS7","Dynamic-Obstacles-8x8","MultiRoom-N2-S4","MemoryS9",
    "Unlock","Fetch-8x8-N3","PutNear-6x6-N2","RedBlueDoors-8x8","ObstructedMaze-1Dlhb",
)


def oracle(task):
    import gymnasium as gym
    import minigrid
    repo = Path(minigrid.__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=repo,text=True).strip()
    insist(git("rev-parse","HEAD")==PIN and not git("status","--porcelain","--","minigrid"),
           "expected unmodified MiniGrid checkout",PIN)
    if "MiniGrid-Empty-5x5-v0" not in gym.registry:
        minigrid.register_minigrid_envs()
    env = gym.make(f"MiniGrid-{REGISTRY[task]}-v0").unwrapped
    insist(env.action_space.n==(3 if task==8 else 7),"actions")
    return env


def inventory(obj):
    if obj is None:
        return 0
    k,c,s = obj.encode()
    data = k|(c<<4)|(s<<7)
    if k==7 and obj.contains is not None:
        key,color,_ = obj.contains.encode()
        insist(key==5,"non-key contents")
        data |= (color+1)<<9
    return int(data)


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
    if env is not None:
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
        insist(record["pose"]==pose and inventory(env.carrying)==record["inventory"],"final state",label)
    else:
        reward = record["reward"]
    insist(struct.pack("<f",reward)==struct.pack("<f",record["reward"]),"FP32 reward",label)
    sign = int(reward>0)-int(reward<0)
    insist(result==sign,"result",label)
    return struct.pack("<fiii",reward,steps,sign,0)


def digest(tape):
    h = 14695981039346656037
    for b in tape:
        h = ((h^b)*1099511628211)&0xffffffffffffffff
    return f"{h:016x}"


def plan(task):
    args = flags(json.loads(FILE.read_text()),task,seeds(task)[0],N)
    return args+MARKS+["--save-dir","STORE"],args+["--mode","eval","--resume-dir","STORE","--trace-eval"]


def capture(task,file,keep):
    with tempfile.TemporaryDirectory() as tmp,output(file) as f:
        emit(f,metadata())
        folder = keep/TASKS[task] if keep else Path(tmp)/"models"
        for j,command in enumerate(plan(task)):
            argv = [str(folder) if x=="STORE" else x for x in command]
            r = run(io.StringIO(),"trace" if j else "reconstruct",argv,dual_clock=True)
            r["cmd"] = ["STORE" if x==str(folder) else x for x in r["cmd"]]
            if "stderr" in r:
                r["stderr"] = r["stderr"].replace(str(Path.home()),"~").replace(str(folder),"STORE")
            if not r["ok"]:
                emit(f,r)
                return False
            if j==0:
                emit(f,r)
                hashes = {seed:hashlib.sha256((folder/f"seed-{seed}.ckpt").read_bytes()).hexdigest()
                          for seed in seeds(task)}
                emit(f,dict(event="checkpoints",sha256=hashes))
            else:
                tape = [x for x in r["rows"] if x["type"]=="game"]
                r["rows"] = [x for x in r["rows"] if x["type"]!="game"]
                emit(f,r)
                for game in tape:
                    emit(f,game)
        emit(f,metadata())
    return True


def fingerprint(r):
    return [{k:v for k,v in x.items() if k not in ("train_s","evaluation_s")}
            for x in r["rows"] if x["type"] in ("initial","policy")]


def audit(job):
    task,folder,replay = job
    file = folder/(TASKS[task]+".jsonl.gz")
    records = iter(read(file))
    host,train,models,trace = [next(records) for _ in range(4)]
    insist(host["event"]=="machine" and train["exit_ns"]<trace["launch_ns"],"host or overlap")
    for r,args in zip((train,trace),plan(task),strict=True):
        insist(r["cmd"]==["./metalpuffer",*map(str,args),"--jsonl","-"],"command")
    old = next(x for x in read(BASE/"raw/confirm"/file.name) if x.get("arm")=="population")
    insist(fingerprint(train)==fingerprint(old),"different training record",task)
    g = io_check(train,dual_clock=True)
    ev = io_check(trace,dual_clock=True)
    insist(g["summary"][0]["training_decisions"]==N*1_000_000 and len(g["policy"])==N*7,"training")
    s = ev["summary"][0]
    insist(s["training_decisions"]==0 and s["optimizer_updates"]==0 and ev["config"][0]["trace_eval"]
           and ev["ready"][0]["prior_steps"]==1_000_000 and len(ev["policy"])==N,"traced evaluation")
    insist(models["event"]=="checkpoints" and set(models["sha256"])==set(map(str,seeds(task))) and
           len(set(models["sha256"].values()))==N,"checkpoints")
    env = oracle(task) if replay else None
    n = wins = steps = caps = both = 0
    total = 0.
    for i,seed in enumerate(seeds(task)):
        expected,actual = g["policy"][-N+i],ev["policy"][i]
        insist(actual["seed"]==ev["initial"][i]["hyper"]["seed"]==seed,"seed")
        insist(expected["weight_digest"]==ev["initial"][i]["weight_digest"],"loaded weights")
        insist(actual["eval_episodes"]==GAMES and actual["steps"]==1_000_000,"budget")
        for key in expected:
            if key not in ("train_s","evaluation_s"):
                insist(actual[key]==expected[key],seed,key)
        tape = bytearray()
        for lane in range(GAMES):
            r = next(records)
            score = verify_game(env,r,seed,lane)
            tape.extend(score)
            n += 1
            steps += r["steps"]
            wins += int(r["result"]==1)
            caps += int(r["truncated"])
            both += int(r["terminated"] and r["truncated"])
            total += struct.unpack_from("<f",score)[0]
        insist(digest(tape)==expected["eval_digest"],"episode digest",task,seed)
    end = next(records)
    if env:
        env.close()
    insist(end["event"]=="machine" and next(records,None) is None,"extra or missing events")
    for key in ("sources","binary","cpu","system","compiler"):
        insist(host[key]==end[key],"changed measurement host",key)
    insist(steps==s["evaluation_decisions"]==g["point"][-1]["evaluation_decisions"] and n==N*GAMES,
           "steps or games")
    insist(abs(total/n-s["mean_return"])<1e-12 and abs(wins/n-s["success"])<1e-12,"quality")
    print("PASS",TASKS[task],n,"games",steps,"decisions",flush=True)
    return dict(task=task,games=n,wins=wins,steps=steps,caps=caps,both=both,mean=total/n,
                commit=host["commit"],binary=host["binary"],source=host["sources"],replay=replay)


def report(rows):
    insist([r["task"] for r in rows]==list(range(16)) and all(r["replay"] for r in rows),
           "all Farama games required")
    for key in ("binary","source"):
        insist(len({r[key] for r in rows})==1,"inconsistent build",key)
    count = sum(r["games"] for r in rows)
    steps = sum(r["steps"] for r in rows)
    text = ["# External replay of the final policy evaluations","",
            f"All {count:,} held-out games and {steps:,} actions in the "
            "[population study](QUALITY.md) were checked in the "
            f"[unmodified Python environments](https://github.com/Farama-Foundation/Minigrid/tree/{PIN}). "
            "Every task used all 512 recorded training seeds and all 100 evaluation "
            "episodes for each policy, including all unsuccessful policies.","",
            "The original study saved digests. This audit trained the same seeds again, "
            "required every recorded non-clock field at all seven checkpoints to match, "
            "then restored the final snapshots and recorded the actions in a separate "
            "evaluation. Each process reported the same weight and score digests as the "
            "original study. Replay was outside the performance measurements. This "
            "replication adds no independent seeds.","",
            "The Python check applied each action to the prescribed fresh game. "
            "It checked for premature rewards and boundaries, matched the final pose "
            "and inventory and compared termination, truncation, length and every reward "
            "at FP32 precision. It reconstructed each policy's digest from the external "
            "scores. Replaying actions tests the environment and scoring. The inference "
            "and optimizer have [separate numerical tests](ARCHITECTURE.md).","",
            "Both flags can be set on the final decision. The last column is the "
            "number of those events, included in the truncation count.",""]
    text += table("Task|Games|Actions|Wins|Win rate|Return|Truncations|Both flags")
    for r in rows:
        t = r["task"]
        text.append(row(LABELS[t],
                        f'{r["games"]:,}',f'{r["steps"]:,}',f'{r["wins"]:,}',
                        pct(r["wins"]/r["games"]),f'{r["mean"]:.5f}',f'{r["caps"]:,}',r["both"]))
    text += ["","## Reproduction","",
            "The [replay instructions](EVIDENCE.md#game-and-inference-replay) generate new action records, model exports, CPU scores and rounding diagnostics. These raw files are omitted.",""]
    return "\n".join(text)+"\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=["capture","audit"])
    cli.add_argument("folder",type=Path)
    cli.add_argument("--keep",type=Path)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--tasks",type=int,nargs="+",default=list(range(16)),choices=range(16))
    cli.add_argument("--report",type=Path)
    cli.add_argument("--digest-only",action="store_true",help="skip Farama, cannot generate a report")
    args = cli.parse_args()
    insist(len(set(args.tasks))==len(args.tasks),"duplicate task")
    if args.mode=="capture":
        insist(not args.report and not args.digest_only,"wrong mode")
        args.folder.mkdir(parents=True)
        if args.keep:
            args.keep.mkdir(parents=True)
        failed = []
        for task in args.tasks:
            if not capture(task,args.folder/(TASKS[task]+".jsonl.gz"),args.keep):
                failed.append(task)
        insist(not failed,"training or recording failed",failed)
        return
    insist(not args.keep and not (args.report and args.digest_only),"invalid audit options")
    jobs = [(task,args.folder,not args.digest_only) for task in args.tasks]
    if args.jobs==1:
        rows = list(map(audit,jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(audit,jobs))
    if args.report:
        content = report(rows)
        with args.report.open("x") as out:
            out.write(content)
    print("PASS","archive digests" if args.digest_only else "external Farama",
          sum(r["games"] for r in rows),"games",sum(r["steps"] for r in rows),"decisions")


if __name__=="__main__":
    main()
