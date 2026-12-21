"""Attach only labeled diagnostic evidence. No trial, agent or pilot credit is granted."""
from __future__ import annotations

import csv
from pathlib import Path
import statistics
import time

from .common import EXACT, PIN, REPO, git, read, require, sha
from .monitor import sample
from .report import report
from .store import Journal


def inspect_lab(lab):
    lab=Path(lab).resolve()
    records=lab/"records"
    evidence=lab/"exact-cpu"/"bench/verification/evidence"
    host=read(lab/"prerequisites"/"host-before.json")
    published=read(records/"published/historical.json")
    release=read(records/"baseline-01/outcomes.json")
    faults=read(records/"faults-01/verdict.json")
    require(published["release"]==PIN and published["kind"]=="archive audit only","bad archive")
    require(git(lab/"exact-cpu","rev-parse","HEAD")==EXACT,"different challenger")
    with (evidence/"launches.csv").open() as file:
        runs=[r for r in csv.DictReader(file) if r["phase"]=="confirm"]
    weak=[int(r["seed"]) for r in runs if float(r["raw_score"])<700]
    cpu=dict(title="Earlier CPU challenger",revision=EXACT,policies=len(runs),below_700=weak,
             median_ms=statistics.median(float(r["launch_to_score_s"])*1000 for r in runs),
             evaluation_ms=statistics.median(float(r["verification_s"])*1000 for r in runs),
             table_sha=sha(evidence/"launches.csv"))
    summary=dict(archive=published,challenger=cpu,faults=faults,release=release)
    full=records/"replay30-audit"/"conclusion.json"
    if full.exists():
        summary["replay"]=read(full)
    else:
        example=read(records/"cpu42"/"verdict.json")
        summary["replay"]=dict(completed=1,seed=42,decisions=example["audit"]["decisions_checked"],
                               games=1024,raw=example["runs"]["packed"]["score"])
    for variant in ("probe","ssd-probe"):
        src=lab/"prerequisites"/"met4l-03"/(variant+".json")
        if src.exists():
            probe=read(src)
            summary.setdefault("probes",{})[variant]=probe
            summary["model"]=dict(name="DeepSeek-V2-Lite · CPU",time_s=probe["time_s"],matches=probe["matches"])
    root=lab/"inspection"
    with Journal(root,create=True) as j:
        require(not j.get("start") and not j.one("SELECT id FROM launches"),"wrong diagnostics root")
        j.set("phase","preflight")
        j.set("hardware",host["hardware"])
        j.set("engine",git(REPO,"rev-parse","HEAD"))
        j.set("diagnostics",summary)
        j.set("blocker","Both native GPU checks reported no Metal device. Localhost binding was denied. "
              "The pilot and campaign have not started.")
        j.observe(sample(lab,pressure=False))
        keys={"archive_integrity":published["aggregate"],"historical_challenger":cpu,
              "fault_drill":faults,"gpu_reproduction":release,"scorer_replay":summary["replay"],
              "model_probe":summary.get("model")}
        for name,item in keys.items():
            if item and j.get("diagnostic:"+name)!=item:
                with j.tx():
                    j.set("diagnostic:"+name,item)
                    j.event("diagnostics",name,item)
        j.checkpoint()
        return report(j)
