"""python3 -m tools.metalswarm --help"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

from . import supervisor
from .archive import audit
from .bench import check_evidence, make_spec
from .clockwork import readiness
from .common import (DEFAULT, HERE, MACHINE, PIN, REPO, SCHEDULE, Blocked, Invalid, canonical,
                     digest, git, lock, read, require, seal, sha)
from .engine import prerequisites
from .faults import drill
from .models import files_for
from .monitor import hardware, metal_device, sample
from .report import done, report, snapshot, truth
from .store import Journal
from .trials import building, group, one, retire
from .workspace import source_check, verify_manifest


def parser():
    p=argparse.ArgumentParser(description="MetalSwarm · on-device Breakout research")
    p.add_argument("--root",type=Path,default=DEFAULT,help="private laboratory directory")
    sub=p.add_subparsers(dest="command",required=True)
    def command(name,help):
        item=sub.add_parser(name,help=help)
        item.add_argument("--root",type=Path,default=argparse.SUPPRESS)
        return item
    s=command("start","start or reconnect the detached local watchdog")
    s.add_argument("--agents",type=int,choices=[32],default=32)
    s.add_argument("--hours",type=int,choices=[24],default=24)
    s.add_argument("--backend",choices=("auto","apple","met4l","gguf"),default="auto")
    s.add_argument("--model",type=Path,help="local GGUF or met4L weight directory")
    s.add_argument("--met4l",type=Path,help="met4L checkout with source")
    s.add_argument("--tokenizer",type=Path)
    s.add_argument("--tokenizer-python",type=Path)
    s.add_argument("--port",type=int,default=8765)
    s.add_argument("--validate-only",action="store_true",help="validate command and code pins without launching")
    command("doctor","check local prerequisites")
    command("pause","pause at a safe boundary")
    command("resume","resume without resetting the deadline")
    command("stop","close the campaign permanently after the current trial")
    command("report","export evidence, CSV files, summary, patches and dashboard")
    command("done","independently recheck all acceptance criteria")
    command("status","show live state").add_argument("--json",action="store_true")
    r=command("replay","separate clean development replay for one experiment")
    r.add_argument("--experiment",type=int,required=True)
    r.add_argument("--seed",type=int,help="one of that experiment's original development seeds")
    a=command("audit-archive","verify the local historical study objects")
    a.add_argument("out",type=Path)
    t=command("drill","isolate and test invalid data and process interruption")
    t.add_argument("source",type=Path)
    t.add_argument("out",type=Path)
    for name in ("_worker","_watch"):
        command(name,argparse.SUPPRESS)
    return p


def settings(a):
    result={k:getattr(a,k) for k in ("backend","agents","hours","port")}
    require(1024<=a.port<=65535,"choose a non-privileged port")
    for key in ("model","met4l","tokenizer","tokenizer_python"):
        val=getattr(a,key)
        if val is not None:
            result[key]=str(val.expanduser().absolute())
    if a.backend=="gguf":
        files_for("gguf",a.model)
    if a.backend=="met4l":
        files_for("met4l",a.model,a.tokenizer,a.tokenizer_python)
    return result


def fresh_replay(root,eid,seed):
    with Journal(root,readonly=True) as j:
        ref=read(j.get("reference"))
        verify_manifest(ref,full=True)
        probe=Path(j.get("original_probe"))
        exp=one(j,eid)
        require(exp["revision"] and exp["kind"]!="control-only","no development candidate")
        known=j.results(f"x{eid}-cross")
        candidates={r["seed"]:r for r in known if r["arm"]=="CC" and r["state"]=="verified"}
        require(candidates,"nothing eligible to reproduce")
        if seed is None:seed=next(iter(candidates))
        require(seed in candidates and seed<SCHEDULE["final_seed_range"][0],"unknown development seed")
        revision=j.get("engine")
        original=candidates[seed]
    require(metal_device(),"Metal unavailable")
    folder=root/"replays"/f"x{eid}-{time.time_ns()}"
    with Journal(folder,create=True) as clone:
        clone.set("engine",revision)
        (folder/"trees").mkdir()
        replica=building(clone,exp,ref,"replica",search=False)
        try:
            spec=make_spec(seed,"candidate",ref,probe,replica,trainer=True,scorer=True)
            row,=group(clone,"independent-replay",[spec],ref,replica)
            require(check_evidence(row) and all(row[k]==original[k] for k in ("policy","games","score")),
                    "independent replay does not reproduce the outcome")
            clone.checkpoint()
            return {"reproduced":True,"revision":row["revision"],"seed":seed,
                    "score":row["score"],"wall_ms":row["wall_ms"],"evidence":str(folder)}
        finally:
            retire(clone,replica)


def print_status(j,as_json):
    d=snapshot(j) if as_json else truth(j)
    if as_json:
        print(json.dumps(d,sort_keys=True,allow_nan=False))
        return
    print(f"MetalSwarm {d['state']} · {d['phase']}")
    print(f"{d['agents']['credited']}/32 credited agents | {d['coverage']['elapsed']/3600:.3f}/24 hours")
    if d["reason"]:print(d["reason"])
    if d["url"]:print("Dashboard",d["url"])
    elif (j.root/"dashboard.html").exists():print("Saved view",(j.root/"dashboard.html").as_uri())
    print("Evidence",j.root)


def dispatch(a):
    command=a.command
    root=a.root.expanduser().resolve()
    if command=="start":
        config=settings(a)
        if a.validate_only:
            from .roles import ROLES,PROTECTED
            require(len(ROLES)==32 and len(PROTECTED)>=4,"role allocation")
            print(json.dumps(dict(command=config,revision=source_check(),reference=PIN,
                  contract=sha(HERE/"contract.json"),launched=False,root=str(root)),indent=2))
        else:
            print(json.dumps(supervisor.launch(root,config),indent=2))
        return 0
    if command=="_watch":return supervisor.watch(root)
    if command=="_worker":return supervisor.worker_entry(root)
    if command=="audit-archive":
        print(json.dumps(audit(a.out),indent=2))
        return 0
    if command=="drill":
        print(json.dumps(drill(a.source,a.out),indent=2))
        return 0
    if command=="doctor":
        machine=hardware()
        result=dict(host=machine,metal=metal_device(),sample=sample(root if root.exists() else root.parent),
                    release=PIN,revision=source_check(),python=sys.version.split()[0])
        print(json.dumps(result,indent=2))
        return 0 if result["metal"] and machine["chip"]=="Apple M4" else 2
    if command=="replay":
        print(json.dumps(fresh_replay(root,a.experiment,a.seed),indent=2))
        return 0
    with Journal(root,readonly=command in ("status","done")) as j:
        if command=="status":print_status(j,a.json)
        elif command=="report":
            with lock(MACHINE):print(report(j))
        elif command=="done":print(done(j))
        elif command in ("pause","resume","stop"):
            if command=="resume":
                require((root/"settings.json").is_file(),"no launch settings in this evidence directory")
            j.request(command)
            if command=="resume":print(json.dumps(supervisor.launch(root,read(root/"settings.json")),indent=2))
            elif command=="stop":
                try:
                    with lock(root/"supervisor.lock"):
                        from .engine import finish
                        finish(j,"operator stop")
                        report(j)
                except Blocked:
                    pass
            print_status(j,False)
    return 0


def main():
    os.umask(0o077)
    try:
        return dispatch(parser().parse_args())
    except (Blocked,Invalid,FileNotFoundError,PermissionError) as exc:
        print(f"MetalSwarm: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
