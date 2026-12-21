"""Evidence-based views, exports and fail-closed acceptance status."""
from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
import statistics
import time

from .clockwork import coverage, phase, readiness
from .common import (CONTRACT, DAY, HERE, PIN, REPO, Blocked, Invalid, atomic, canonical, digest,
                     git, inventory, read, require, sha, strict_loads)
from .research import concise, current_best
from .roles import ROLES
from .statistics import paired
from .store import Journal


def stale(j):
    expected=j.get("engine")
    if not expected:return False
    try:
        return expected!=git(REPO,"rev-parse","HEAD") or bool(git(REPO,"status","--porcelain","--",
                  "tools/metalswarm","src","examples","shaders","runtime","envs","bench/learning",
                  "bench/head_to_head","bench/cross-platform","Makefile"))
    except Exception:
        return True


def gates(j):
    pilot=j.get("pilot_passed")
    live=readiness(j,False)
    elapsed=coverage(j)
    conclusion=j.get("final_complete")
    hold=j.get("holdout",{})
    cold=j.get("cold",[])
    frozen=j.get("freeze",{})
    complete=bool(hold.get("complete") and hold.get("final") and hold.get("pairs")==100)
    parity=bool(conclusion and complete and j.get("release") and frozen and
                conclusion["regression"]["passed"])
    reproducible=bool(parity and len(cold)==10 and all(x["passed"] for x in cold))
    ok=bool(reproducible and not j.get("stale") and not frozen.get("control_only")
            and hold.get("speed") and hold.get("quality") and conclusion["eligible"])
    return {"Four-agent pilot":bool(pilot),"32 local agents":bool(j.get("start") and not live["missing"]),
            "Full 24-hour campaign":elapsed["full"],"Environment parity":parity,
            "Numerical correctness":parity,"Learning quality":bool(complete and hold.get("quality") and parity),
            "Verified below 500 ms":ok,"Reproducibility":reproducible}


def truth(j):
    current=time.time()
    book=coverage(j,current)
    result=gates(j)
    blocking=j.get("blocker")
    status=phase(j)
    stale_result=j.get("stale",False)
    if j.get("finished"):state="finished"
    elif j.get("requested")=="stop":state="stopping"
    elif j.get("requested")=="pause":state="paused"
    elif blocking:state="blocked"
    elif current-j.get("heartbeat",0)>90:state="offline"
    elif book["start"] and j.get("pilot_passed") and result["32 local agents"]:state="running"
    else: state="preparing"
    return dict(phase=status,state=state,coverage=book,gates=result,now=current,
        latest=j.get("heartbeat"),reason=blocking,finished=j.get("finished"),
        stale=stale_result,engine=j.get("engine"),revision=j.get("freeze",{}).get("revision"),
        reference=PIN,pilot=j.get("pilot_passed"),agents=readiness(j,False),
        host=j.get("hardware",{}),url=j.get("url") if j.get("dashboard_ready") else None,
        commitment=j.get("commitment"),holdout=j.get("holdout"),cold=j.get("cold"),
        controls=j.get("initial_baseline"),diagnostics=j.get("diagnostics",{}),
        profile=j.get("profile_summary"),phase_name=status)


def snapshot(j):
    view=truth(j)
    best=current_best(j)
    if best:
        view["best"]=concise(best)|{"revision":best["revision"],
                   "measurement":strict_loads(best["outcome"])}
    view["experiments"]=[concise(r)|dict(review=strict_loads(r["review"]) if r["review"] else None,
              reviewer=r["reviewer"],parents=strict_loads(r["parents"]),revision=r["revision"],
              expected=r["expected"],command=r["command"],updated=r["updated"])
              for r in j.rows("SELECT * FROM experiments ORDER BY updated DESC LIMIT 60")]
    view["counts"]={r["state"]:r["n"] for r in j.rows("SELECT state,COUNT(*) n FROM experiments GROUP BY state")}
    view["workers"]=j.rows("""SELECT id,family,brief,protected,phase,last_seen,last_action,calls,decisions,
        contributions,evidence,priority,failures,(SELECT hypothesis FROM experiments e WHERE e.owner=a.id
        ORDER BY updated DESC LIMIT 1) AS hypothesis FROM agents a ORDER BY id""")
    view["memory"]=[dict(agent=x["agent"],at=x["at"],topic=x["topic"],detail=strict_loads(x["detail"]))
                 for x in j.rows("SELECT * FROM memory WHERE shared=1 ORDER BY id DESC LIMIT 20")]
    view["events"]=[dict(at=x["at"],actor=x["actor"],kind=x["kind"],seq=x["seq"],detail=x["detail"][:500])
                 for x in j.rows("SELECT * FROM events ORDER BY seq DESC LIMIT 30")]
    view["readings"]=[strict_loads(r["detail"]) for r in reversed(
                       j.rows("SELECT detail FROM resources ORDER BY id DESC LIMIT 30"))]
    view["launches"]={r["state"]:r["n"] for r in j.rows("SELECT state,COUNT(*) n FROM launches GROUP BY state")}
    view["final_count"]=j.one("SELECT COUNT(*) n FROM launches WHERE group_name='final' AND state='verified'")["n"]
    # No seed IDs are exposed to workers or included in the dashboard payload.
    view["series"]=[]
    for item in reversed(j.rows("""SELECT group_name,arm,finished,evidence FROM launches
                WHERE state='verified' AND arm IN ('candidate','baseline','CC','BB')
                ORDER BY id DESC LIMIT 180""")):
        ev=strict_loads(item["evidence"])
        view["series"].append({k:item[k] for k in ("group_name","arm","finished")} |
                              {k:ev[k] for k in ("wall_ms","score","eval_ms","exit_ms")})
    model=j.one("""SELECT COUNT(*) calls, SUM(CASE WHEN state='running' THEN 1 ELSE 0 END) active,
       SUM(CASE WHEN state='used' THEN 1 ELSE 0 END) decisions,
       SUM(CASE WHEN state IN ('failed','interrupted','invalid') THEN 1 ELSE 0 END) failures,
       SUM(output_tokens) tokens,SUM(elapsed) seconds,SUM(input_tokens) inputs FROM inference""")
    model["name"]=j.get("model_probe",{}).get("backend")
    if j.get("model") and Path(j.get("model")).is_file():
        model["name"]=read(j.get("model"))["model"]
    view["inference"]=model
    view["budgets"]=j.get("bottlenecks",{})
    view["journal"]=(j.one("SELECT seq,hash FROM events ORDER BY seq DESC LIMIT 1") or {})
    return view


def render(data,*,token=None):
    template=(HERE/"dashboard.html").read_text()
    payload=canonical(dict(view=data,csrf=token)).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    return template.replace("__METALSWARM_STATE__",payload).encode()


def export_table(file,rows,columns=None):
    buf=io.StringIO()
    cols=columns or list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=cols,lineterminator="\n",extrasaction="ignore")
    w.writeheader()
    for row in rows:
        clean={}
        for k,v in row.items():
            if isinstance(v,(list,dict)):v=canonical(v)
            if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@","\t","\r")):
                v="'"+v
            clean[k]=v
        w.writerow(clean)
    atomic(file,buf.getvalue().encode())


def recheck_final(j):
    from .bench import check_evidence,compare_plan
    from .workspace import verify_manifest
    if not j.get("freeze"):return False
    freeze=j.get("freeze")
    manifest=read(j.get("build:final"))
    reference=read(j.get("reference"))
    verify_manifest(reference,full=True)
    verify_manifest(manifest,full=True)
    require(freeze["build"]==manifest["digest"] and freeze["revision"]==manifest["revision"] and
            freeze["config"]==manifest["config"] and freeze["reference"]==reference["digest"] and
            freeze==read(j.root/"finalist.json"),"frozen manifest changed")
    order=j.unseal()
    plan=compare_plan(order,reference,Path(j.get("original_probe")),manifest)
    saved=j.rows("SELECT planned FROM launches WHERE group_name='final' ORDER BY position")
    require([strict_loads(x["planned"]) for x in saved]==plan,"final schedule differs")
    data=j.results("final")
    for row in data:
        if row["state"]=="verified":check_evidence(row)
    computed=paired(data,order,final=True)
    require(j.get("holdout")==computed,"final analysis changed")
    for i in range(10):
        rows=j.results(f"cold-{i:02}")
        require(len(rows)==2 and [r["arm"] for r in rows]==["first","second"],"cold launch coverage")
        for row in rows:check_evidence(row)
        require(rows[0]["seed"]==rows[1]["seed"] and rows[0]["games"]==rows[1]["games"] and
                rows[0]["policy"]==rows[1]["policy"],"independent build does not reproduce")
    return True


def done(j):
    j.chain()
    j.verify_contract()
    require(not stale(j),"stale code")
    require(j.get("finished") and j.get("final_complete"),"campaign incomplete")
    require(recheck_final(j),"no finalist")
    result=gates(j)
    require(all(result.values()),"unverified objectives: "+", ".join(k for k,v in result.items() if not v))
    return "PASS 32 agents, 24 h, 100 pairs, quality, parity and verified sub-500 ms"


def write_snapshot(j):
    data=snapshot(j)
    atomic(j.root/"dashboard.html",render(data))
    return data


def markdown(data):
    h=data["holdout"] or {}
    lines=["# MetalSwarm local run report","",
           f"State **{data['state']}**. Phase **{data['phase']}**.",
           f"Reference \u0060{PIN}\u0060. Engine \u0060{data['engine'] or 'unrecorded'}\u0060.",""]
    if data.get("reason"):lines.extend([data["reason"],""])
    lines += ["| Objective | Status |","|---|---|"]
    lines.extend(f"| {label} | {'PASS' if v else 'Not established'} |" for label,v in data["gates"].items())
    c=data["coverage"]
    lines+=["",f"Recorded coverage {c['observed']/3600:.3f} hours. Downtime {c['downtime']:.1f} seconds.",
            f"{data['agents']['credited']} of 32 agents made attributable decisions.",
            "","## Evidence","",
            f"Final paired launch records independently verified: {data['final_count']} of 200.",
            "The endpoint is fixed-budget launch to the verified final export. No first crossing is inferred.",""]
    if data.get("controls"):
        base=data["controls"]
        lines+=["### Fresh baseline","",
                f"Median {base['stages']['wall_ms']['median']:.3f} ms, {base['successes']}/{base['count']} at 700.",""]
    if h.get("complete"):
        alt,ci=h["candidate"],h["bootstrap"]
        lines+=["### Frozen decision","",f"Candidate \u0060{data['revision']}\u0060.",
            f"Median {alt['latency_ms']['median']:.3f} ms, one-sided upper 95% {ci['upper95_ms']:.3f} ms. "
            f"p90 {alt['latency_ms']['p90']:.3f} ms, p95 {alt['latency_ms']['p95']:.3f} ms, "
            f"worst {alt['latency_ms']['worst']:.3f} ms.",
            f"Mean score {alt['points']['mean']:.4f}, {alt['successes']}/100 at 700. "
            f"Paired mean difference {ci['mean_delta_points']:.4f}, lower 95% {ci['lower95_delta_points']:.4f}.",
            f"Quality decision **{h['quality_label']}**.","",
            "The paired bootstrap resampled training seeds 20,000 times.",""]
        for target,t in h["targets"].items():
            lines.append(f"- {target} ms. Joint fraction {t['joint']:.1%}. Median-only result {t['median_only']}. "
                         f"Statistical eligibility {t['eligible']}.")
        lines+=["",f"Gap from 500 ms {alt['latency_ms']['median']-500:+.3f} ms.",""]
    else:
        lines+=["No complete final comparison. Latency, quality bounds and the practical M4 limit remain unknown.",""]
    if data.get("cold"):
        for name in ("first","second"):
            vals=[r[name] for r in data["cold"] if r[name] is not None]
            if vals:lines.append(f"- {name.title()} launches, n={len(vals)}, median {statistics.median(vals):.3f} ms.")
    lines+=["","## Local artifacts","","Inspect the SQLite journal, the CSV exports, and the per-launch raw files. "
            "First and second launches, diagnostic builds, archive replays and development pairs are separate.",
            "","## Next research",""]
    if data.get("budgets"):
        ms=data["budgets"]
        slow=max(("engine_ms","eval_ms","overhead_ms"),key=lambda k:ms.get(k,{}).get("median",0))
        lines.append(f"The largest measured baseline stage was {slow} at {ms[slow]['median']:.3f} ms. "
                     "Recheck it on matching exports before proposing another change.")
    else:
        lines.append("Reproduce the fresh baseline and complete the pilot before selecting an optimization.")
    return "\n".join(lines)+"\n"


def report(j):
    folder=j.root/"report"
    folder.mkdir(exist_ok=True)
    j.set("stale",stale(j))
    history=j.chain()
    data=write_snapshot(j)
    atomic(folder/"summary.json",data)
    atomic(folder/"REPORT.md",markdown(data).encode())
    for name in ("agents","memory","inference","experiments","resources","events","clocks","jobs"):
        rows=j.rows(f"SELECT * FROM {name}")
        columns=[x["name"] for x in j.rows(f"PRAGMA table_info({name})")]
        export_table(folder/(name+".csv"),rows,columns)
    trials=[]
    for rec in j.rows("SELECT * FROM launches ORDER BY id"):
        if rec["group_name"]=="final" and not j.get("freeze"):continue
        data=strict_loads(rec.pop("evidence") or "{}")
        trials.append(rec|data)
    columns=list(dict.fromkeys(["id","group_name","position","seed","arm","state","revision",
            "wall_ms","score","audit","probe","error"]+[k for r in trials for k in r]))
    export_table(folder/"all-launches.csv",trials,columns)
    export_table(folder/"final-pairs.csv",[r for r in trials if r["group_name"]=="final"],columns)
    if j.get("freeze"):
        rev=j.get("freeze")["revision"]
        atomic(folder/"candidate.patch",git(REPO,"format-patch","-1","--stdout",rev,binary=True))
    if j.get("engine"):
        atomic(folder/"engine.patch",git(REPO,"diff","--binary",PIN,j.get("engine"),"--",
                                        "tools/metalswarm","bench/metalswarm",binary=True))
    details={}
    for sub in ("analyses","trials","patches","builds","profiles","regression","faults","baseline","models"):
        if (j.root/sub).exists():
            details[sub]=inventory(j.root/sub,exclude={"__pycache__"})
    atomic(folder/"manifest.json",dict(chain=history,contract=j.get("contract"),raw=details,
             commitment=j.get("commitment"),reference=j.get("reference_digest"),
             files={f.name:sha(f) for f in folder.iterdir() if f.is_file() and f.name!="manifest.json"}))
    return folder/"REPORT.md"
