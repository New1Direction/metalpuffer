"""Run the extra strength check with the existing uninstrumented Duel referee."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from random import Random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
B = HERE.parent
ROOT = B.parents[1]
JUDGE = B.parent/"logs/h2h-b48/tools"
sys.path[:0] = [str(JUDGE), str(B.parent/"flash_regression")]
import h2h_eval as judge
import audit as flash
import run
from run import other, require, read, sha, git

PINS = dict(before="b97b089bbee59b11b5aac650b93e522a0a3711f9",
            after="caefdb23243c48e57be3fd5efc6aec2ff6fc72ea")
run.PINS.update(PINS)
TOOLS = ("h2h_eval.py", "gpu_duel_arena_eval.metal")
FIRST, N, BLOCK = 277001, 2048, 64
EPISODES = 81920


def design(pilot):
    if pilot:
        return [(FIRST-1, "before", "before")]
    rng = Random(27709811)
    seeds = list(range(FIRST, FIRST+N))
    rng.shuffle(seeds)
    order = [(a,b) for a in PINS for b in PINS]*(N//4)
    rng.shuffle(order)
    return [(s,a,b) for s,(a,b) in zip(seeds,order,strict=True)]


def chunks(pilot):
    schedule = design(pilot)
    for i in range(0,len(schedule),BLOCK):
        yield ("pilot" if pilot else f"pairs-{i//BLOCK:02}")+".zip", schedule[i:i+BLOCK]


def pinned():
    hashes = {}
    for name in TOOLS:
        item = JUDGE/name
        digest = sha(item)
        for rev in PINS.values():
            ref = git("show", rev+":"+item.relative_to(ROOT).as_posix())
            require(hashlib.sha256(ref).hexdigest()==digest, "changed referee")
        hashes[name] = digest
    require(judge.NUM_ENVS==4096 and judge.EPISODES==EPISODES and judge.TIMEOUT_S==120,
            "referee settings")
    hashes["bench.sh"] = sha(B.parent/"bench.sh")
    require(sha(ROOT/"examples/gpu_duel_arena.metal") ==
            hashlib.sha256(git("show",PINS["before"]+":examples/gpu_duel_arena.metal")).hexdigest(),
            "changed shipping environment")
    return dict(pins=PINS, tools=hashes, command=flags(), mp_no_pso_cache=1,
                training_limit=600, eval_limit=judge.TIMEOUT_S, episodes=EPISODES,
                evaluation_seed_offset=9_000_000)


@lru_cache
def flags():
    return run.flags("B")


def shipping_hashes(evidence):
    for side, pin in PINS.items():
        revision = read(evidence/f"build-shipping/{side}.json")["pin"]
        require(revision==pin, "unexpected shipping revision")
        run.PINS[side] = revision
    return flash.sources(evidence, "shipping")


def programs(work):
    hashes = shipping_hashes(work/"evidence")
    parent = work/"build/shipping"
    for side,pin in PINS.items():
        tree = parent/side
        r = read(work/f"evidence/build-shipping/{side}.json")
        require(r["pin"]==pin and sha(tree/"metalpuffer")==hashes[side], "shipping binary")
        require(all(sha(tree/file)==expected for file,expected in r["sources"].items()), "local tree")
    return hashes


def digest(data):
    return hashlib.sha256(data).hexdigest()


def eval_seed(seed):
    return seed+9_000_000


def training(seed, side, folder):
    return ["./metalpuffer",*flags(),"--seed",str(seed),"--log",str(folder/f"{side}.jsonl"),
            "--save",str(folder/f"{side}.ckpt")]


def judging(seed, side, folder):
    return ["./metalpuffer","--env-metal",judge.ENV_FILE,"--eval",str(folder/f"{side}.ckpt"),
            "--eval-opp",str(folder/f"{other(side)}.ckpt"),"--num-envs","4096",
            "--episodes",str(EPISODES),"--seed",str(eval_seed(seed)),"--stochastic","--no-tui"]


def sequence(spec):
    _, train, first = spec
    return [("train",train),("train",other(train)),("play",first),("play",other(first))]


def text(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",",":"))+"\n"


def metrics(path):
    raw = path.read_bytes()
    entries = list(map(json.loads, raw.splitlines()))
    require(len(entries)==flash.ITERS["B"], "training length")
    for i,r in enumerate(entries,1):
        require(r.keys()==flash.LOG_SCHEMA["B"] and r["steps"]==i*flash.STEPS["B"]
                and r["iter"]==i and all(math.isfinite(v) for v in r.values()), "training metrics")
    return dict(count=len(entries), sha256=digest(raw), final=entries[-1])


def estimate(out,seed,side):
    head = judge.HEAD_RE.search(out)
    body = judge.BODY_RE.search(out)
    require(head and body and head[1]=="stochastic" and int(head[2])==EPISODES, "evaluation transcript")
    ret, length, score, ko, w, loss = map(float,body.groups())
    require(0<=score<=1 and 0<=ko<=1 and 0<=w<=1 and 0<=loss<=1 and 0<length<=128
            and math.isfinite(ret) and w+loss<=1+judge.ROUNDING
            and abs(score-(w+.5*(1-w-loss)))<=judge.ROUNDING, "invalid game summary")
    return dict(tag="paired", x=side, y=other(side), eval_seed=eval_seed(seed), mode="stoch",
                episodes=EPISODES, score=score, ko_rate=ko, seat0_win=w, seat0_loss=loss,
                mean_len=length, mean_return=ret)


def train_summary(rec):
    class Transcript:
        def read_text(self, **kwargs):
            return rec["stdout"]+rec["stderr"]
    values = flash.parse_out(Transcript())
    final = rec["log"]["final"]
    require(rec["log"]["count"]==2289 and len(rec["log"]["sha256"])==64 and
            final.keys()==flash.LOG_SCHEMA["B"] and final["iter"]==2289 and
            all(math.isfinite(v) for v in final.values()) and final["steps"]==300023808,"final log")
    require("NaNs=NO" in rec["stdout"] and "steps=300023808" in rec["stdout"] and
            "Saved checkpoint to" in rec["stdout"] and
            abs(values["sps"]-final["sps"])<=.51 and abs(values["ret"]-final["ep_return"])<.00051 and
            abs(values["elo"]-final["elo"])<=.56, "training summary")
    return values


def checkpoint(data, rec):
    require(data[:8]==struct.pack("<II",0x4D505546,9) and len(data)>128 and
            rec["checkpoint"]==digest(data), "checkpoint digest or version")


class Process:
    """Capture the referee's normal command, stdout and stderr without editing its code."""
    def __init__(self, root, folder, item):
        self.root, self.folder, self.item = root, folder, item

    def clean(self, value):
        return (str(value).replace(judge.ENV_FILE, "$ARENA").replace(str(self.folder), "$PAIR")
                .replace(str(self.root), "$SHIPPING").replace(str(ROOT), "$REPO")
                .replace(str(Path.home()), "$HOME"))

    def run(self, cmd, **kwargs):
        r = self.item
        r.update(argv=list(map(self.clean,cmd)), cwd=self.clean(kwargs["cwd"]),
                 start=time.monotonic_ns(), timeout=kwargs["timeout"])
        env = {k:v for k,v in os.environ.items()
               if not k.startswith(("MP_", "H2H_", "STUDY_", "REPLAY_"))}
        try:
            p = subprocess.run(cmd,env=dict(env,MP_NO_PSO_CACHE="1"),**kwargs)
            r.update(rc=p.returncode,stdout=self.clean(p.stdout),stderr=self.clean(p.stderr))
            return p
        except subprocess.TimeoutExpired as e:
            r.update(rc="timeout",stdout=self.clean(e.stdout or ""),stderr=self.clean(e.stderr or ""))
            raise
        finally:
            r.update(stop=time.monotonic_ns())


def play(seed, side, root, folder, rec):
    recorder = Process(root,folder,rec)
    saved = judge.REFEREE, judge.CKPT_DIR, judge.subprocess
    try:
        judge.REFEREE, judge.CKPT_DIR, judge.subprocess = str(root/"before"), str(folder), recorder
        result = judge.run_job(("paired",side,other(side),eval_seed(seed),"stoch"))
    finally:
        judge.REFEREE, judge.CKPT_DIR, judge.subprocess = saved
    require(result==estimate(rec["stdout"]+rec["stderr"],seed,side), "evaluation transcript")
    rec["result"] = result
    return result


def collect_pair(spec, root, archive):
    seed = spec[0]
    data = dict(spec=spec, calls=[])
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            for role,side in sequence(spec):
                rec = dict(role=role, side=side)
                data["calls"].append(rec)
                if role=="train":
                    p = Process(root,folder,rec).run(training(seed,side,folder),cwd=str(root/side),
                                                    capture_output=True,text=True,timeout=600)
                    require(p.returncode==0, "trainer failed")
                    rec["log"] = metrics(folder/(side+".jsonl"))
                    model = (folder/(side+".ckpt")).read_bytes()
                    rec["checkpoint"] = digest(model)
                    checkpoint(model,rec)
                    train_summary(rec)
                else:
                    play(seed,side,root,folder,rec)
        except BaseException as e:
            data["failure"] = Process(root,folder,{}).clean(repr(e))
            raise
        finally:
            for f in folder.iterdir():
                if f.suffix==".ckpt" or "failure" in data:
                    archive.write(f, f"{seed}/{f.name}")
            archive.writestr(f"{seed}/run.json",text(data))
    return data

def check_pair(archive, spec, previous):
    seed = spec[0]
    data = json.loads(archive.read(f"{seed}/run.json"))
    require("failure" not in data and data["spec"]==list(spec), f"pair or failure {seed}")
    scored = {}
    trained = {}
    for (role,side),call in zip(sequence(spec),data["calls"],strict=True):
        require((call["role"],call["side"])==(role,side) and call["rc"]==0
                and previous<call["start"]<call["stop"], "execution order or failure")
        previous = call["stop"]
        command = training if role=="train" else judging
        args = ["$ARENA" if v==judge.ENV_FILE else v for v in command(seed,side,Path("$PAIR"))]
        program = side if role=="train" else "before"
        require(call["argv"]==args and call["cwd"]=="$SHIPPING/"+program and
                call["timeout"]==(600 if role=="train" else 120), "wrong program or arguments")
        if role=="train":
            trained[side] = train_summary(call)
            checkpoint(archive.read(f"{seed}/{side}.ckpt"),call)
        else:
            scored[side] = estimate(call["stdout"]+call["stderr"],seed,side)
            require(scored[side]==call["result"], "scoring mismatch")
    left, right = scored["after"]["score"], 1-scored["before"]["score"]
    score = (left+right)/2
    return dict(seed=seed, train_first=spec[1], play_first=spec[2], before_elo=trained["before"]["elo"],
                after_elo=trained["after"]["elo"], before_return=trained["before"]["ret"],
                after_return=trained["after"]["ret"], seat_zero=left, seat_one=right,
                score=score, difference=100*(2*score-1)), previous


def collect(work, dest, pilot, hold):
    binaries = programs(work)
    spec = pinned()
    root = work/"build/shipping"
    dest.mkdir(parents=True,exist_ok=True)
    for label, group in chunks(pilot):
        with ZipFile(dest/label,"x",compression=ZIP_DEFLATED,compresslevel=5) as archive:
            archive.writestr("plan.json",text(dict(spec=spec,binaries=binaries,pairs=group,
                                                  python=platform.python_version(),
                                                  macos=platform.mac_ver()[0],pilot=pilot)))
            for entry in group:
                while hold and hold.exists():
                    time.sleep(15)
                collect_pair(entry,root,archive)
        print("Completed",label,len(group),"pairs",flush=True)
    require(binaries==programs(work) and spec==pinned(), "changed build or evaluator")


def verify(folder, evidence, pilot):
    spec = pinned()
    hashes = shipping_hashes(evidence)
    expected = list(chunks(pilot))
    rows, previous = [], 0
    for label, group in expected:
        with ZipFile(folder/label) as archive:
            plan = json.loads(archive.read("plan.json"))
            require(plan["spec"]==spec and plan["binaries"]==hashes and plan["pilot"]==pilot
                    and plan["pairs"]==list(map(list,group)), "block design")
            files = {"plan.json"}
            for entry in group:
                files.update(f"{entry[0]}/{f}" for f in ("before.ckpt","after.ckpt","run.json"))
                item, previous = check_pair(archive,entry,previous)
                rows.append(item)
            require(sorted(archive.namelist())==sorted(files), "missing or unexpected archive members")
    require(len({d["seed"] for d in rows})==(1 if pilot else N), "repeated seed")
    print("PASS",len(rows),"pairs,",2*len(rows)*EPISODES,"games")
    return rows


def replay(folder, work, seed):
    binaries = programs(work)
    pilot = seed==FIRST-1
    for label, jobs in chunks(pilot):
        for job in jobs:
            if job[0]!=seed:
                continue
            with ZipFile(folder/label) as archive, TemporaryDirectory() as tmp:
                plan = json.loads(archive.read("plan.json"))
                require(plan["binaries"]==binaries and plan["spec"]==pinned(), "wrong referee")
                old,_ = check_pair(archive,job,0)
                folder = Path(tmp)
                for side in PINS:
                    name = side+".ckpt"
                    (folder/name).write_bytes(archive.read(f"{seed}/{name}"))
                fresh = {}
                for side in job[2],other(job[2]):
                    fresh[side] = play(seed,side,work/"build/shipping",folder,{})["score"]
                print(text(dict(seed=seed, original=old["score"],
                                repeated=(fresh["after"]+(1-fresh["before"]))/2)))
                return
    raise ValueError("Unknown paired seed")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("collect","verify","replay"))
    p.add_argument("folder",type=Path)
    p.add_argument("--work",type=Path,help="Isolated builds from duel_control.py")
    p.add_argument("--evidence",type=Path,help="Built shipping evidence from duel_control.py")
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--seed",type=int,help="One archived seed to play again")
    p.add_argument("--hold",type=Path,help="Pause at the next pair boundary while this file exists")
    p.add_argument("--report",type=Path)
    p.add_argument("--csv",type=Path)
    args = p.parse_args()
    if args.action in ("collect","replay") and not args.work:
        p.error("--work required for device runs")
    if args.action=="collect":
        collect(args.work.resolve(),args.folder,args.pilot,args.hold)
    elif args.action=="replay":
        if args.seed is None:
            p.error("--seed required for replay")
        replay(args.folder,args.work.resolve(),args.seed)
    else:
        if not args.evidence:
            p.error("--evidence required to verify shipping builds")
        rows = verify(args.folder,args.evidence,args.pilot)
        if args.report or args.csv:
            if args.pilot:
                p.error("Pilot cannot enter inference")
            from strength_report import publish
            publish(rows,args.report,args.csv)
