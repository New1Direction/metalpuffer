"""Deliberate integrity and crash drills. Uses a disposable journal, never the live trials."""
from __future__ import annotations

import gzip
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time

from .common import DAY, REPO, Invalid, clean_env, digest, read, require, seal
from .store import Journal
from .validate import OFFSET, episode_bytes, episodes, freshness, metrics, seed_check, training


def victim(role, root):
    with Journal(root) as j:
        if role == "worker":
            job = j.claim()
            require(job and job["name"]=="recoverable","claim failed")
            print(job["lease"],flush=True)
        else:
            j.begin(1)
            j.beat()
            print("reserved",flush=True)
        signal.pause()


def interrupt(role, root, out):
    cmd = [sys.executable,"-m","tools.metalswarm.faults",role,str(root)]
    with (out/(role+".log")).open("xb") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=clean_env(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=log, start_new_session=True)
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                require(selector.select(10),role+" startup timeout (10 s)")
            token = proc.stdout.readline().decode().strip()
            require(token,role+" failed before reservation")
            proc.kill()
            rc = proc.wait(timeout=10)
            require(rc == -signal.SIGKILL,role+" was not killed")
            return token
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


def crash_drill(out):
    root = out/"fault-journal"
    now = time.time()
    with Journal(root, create=True) as j:
        with j.tx():
            j.set("start",now)
            j.set("deadline",now+DAY)
            j.event("test","drill_only",dict(note="no actual training or inference"))
        j.enqueue("recoverable","drill","validation",{})
        j.plan("drill",[dict(seed=42,arm="baseline",revision="drill")])
    token = interrupt("worker",root,out)
    with Journal(root) as j:
        j.recover()
        require(j.one("SELECT state FROM jobs")["state"]=="ready","lease not recovered")
        replacement = j.claim()
        require(replacement and replacement["lease"] != token,"old worker still controls lease")
        try:
            j.settle(token,{"bad":True})
        except Invalid as exc:
            stale = str(exc)
        else:
            raise Invalid("expired worker accepted")
        j.settle(replacement["lease"],{"drill":True})
    require(interrupt("supervisor",root,out)=="reserved","no reservation")
    with Journal(root) as j:
        j.recover()
        j.recover()
        require(j.get("deadline")==now+DAY and j.get("start")==now, "deadline moved")
        result, = j.results("drill")
        require(result["state"]=="failed","lost interrupted launch")
        require(j.claim() is None,"completed worker redelivered")
        try:
            j.begin(1)
        except Invalid as exc:
            relaunch = str(exc)
        else:
            raise Invalid("duplicate launch")
        j.checkpoint()
        return dict(worker_signal="SIGKILL",lease_rejected=stale, recovered_jobs=1,
                    supervisor_signal="SIGKILL",launch_state=result["state"],relaunch_rejected=relaunch,
                    deadline_unchanged=True,chain=j.chain(),repeated_restart=True)


def drill(source, out):
    source, out = Path(source),Path(out)
    out.mkdir(parents=True,exist_ok=False)
    rows = episode_bytes(source/"episodes.csv.gz").splitlines(keepends=True)
    episodes(source/"episodes.csv.gz")
    records = [__import__("json").loads(x) for x in (source/"train.jsonl").read_bytes().splitlines()]
    metrics(records)
    results = {}
    def reject(label, func):
        try:
            func()
        except Invalid as exc:
            results[label] = str(exc)
        else:
            raise Invalid(f"invalid case accepted: {label}")
    for label, changed in (("missing episode", rows[:-1]),("duplicate lane",rows[:2]+rows[1:2]+rows[3:])):
        name = out/(label.replace(" ","-")+".csv.gz")
        seal(name,gzip.compress(b"".join(changed),mtime=0))
        reject(label, lambda: episodes(name))
    recorded = read(source/"result.json")
    cmd = dict(MP_NO_PSO_CACHE=1,eval_seed=recorded["seed"])
    seed_check(cmd,recorded,recorded["training_seed"])
    reject("different seed", lambda:seed_check(cmd,recorded,recorded["training_seed"]+1))
    stale = out/"stale"
    stale.mkdir()
    seal(stale/"command.json",cmd)
    reject("stale output",lambda:freshness(stale,time.time_ns()+1))
    records[-1]["pg_loss"] = float("nan")
    reject("nonfinite metric",lambda:metrics(records))
    crashed = crash_drill(out)
    report = dict(kind="fault injection, excluded from science", invalid=results,
                  crash=crashed,passed=len(results)==5 and crashed["deadline_unchanged"])
    seal(out/"verdict.json",report)
    return report


if __name__ == "__main__":
    require(len(sys.argv)==3 and sys.argv[1] in ("worker","supervisor"),"drill child only")
    victim(sys.argv[1],Path(sys.argv[2]))
