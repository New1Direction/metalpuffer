"""Detached watchdog. No launch agents, login items or remote schedulers."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from .common import (MACHINE, REPO, Blocked, Invalid, atomic, clean_env, lock, read, require,
                     seal, strict_loads)
from .engine import finish, worker
from .report import report, stale, write_snapshot
from .server import LocalServer
from .store import Journal


def local_command(action,root):
    return [sys.executable,"-B","-m","tools.metalswarm",action,"--root",str(root)]


def spawn_watch(root):
    root=Path(root)
    with (root/"guardian.log").open("ab") as log:
        p=subprocess.Popen(local_command("_watch",root),cwd=REPO,env=clean_env(),
                           close_fds=True,start_new_session=True,stdin=subprocess.DEVNULL,
                           stdout=log,stderr=subprocess.STDOUT)
    return p


def launch(root,settings):
    root=Path(root).expanduser().resolve()
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    with lock(root/"launch.lock"):
        with Journal(root,create=True) as j:
            if j.get("finished"):raise Blocked("this campaign is closed, use a new directory")
            # An existing supervisor owns the same root. Do not spawn another.
            try:
                with lock(root/"supervisor.lock"):pass
            except Blocked:
                return dict(state=j.get("phase"),dashboard=j.get("url"),existing=True)
            file=root/"settings.json"
            if not file.exists():
                seal(file,settings)
            elif read(file)!=settings and j.get("start") is None:
                require(j.get("model") is None,"model already established")
                atomic(file,settings,mode=0o400)
            elif read(file)!=settings:
                raise Invalid("frozen campaign settings cannot be changed")
            require(j.get("requested")!="stop","stopped campaign")
            j.set("watch_ready",False)
            j.set("dashboard_ready",False)
            j.set("blocker",None)
            j.set("phase",j.get("phase","setup"))
            child=spawn_watch(root)
            until=time.monotonic()+25
            while child.poll() is None and not j.get("watch_ready") and time.monotonic()<until:
                time.sleep(.1)
            if j.get("blocker"):
                raise Blocked(j.get("blocker"))
            if not j.get("watch_ready"):raise Blocked("watchdog readiness unconfirmed, inspect guardian.log")
            return dict(state=j.get("phase"),dashboard=j.get("url"),pid=child.pid,started=j.get("start"),
                        message="Supervisor ready. The clock requires a successful pilot and active fleet.")


def worker_entry(root):
    try:
        worker(root)
    except (Blocked,Invalid) as exc:
        with Journal(root) as j:
            j.set("blocker",str(exc))
            j.log("blocked",dict(reason=str(exc)))
        return 78
    except BaseException as exc:
        traceback.print_exc()
        with Journal(root) as j:
            j.log("supervisor_crash",dict(error=str(exc),type=type(exc).__name__))
        return 70
    return 0


def heartbeat_snapshot(j):
    # Do not run git, hash files or rebuild dashboard snapshots while the timed lane is occupied.
    try:
        with lock(MACHINE):
            j.set("stale",stale(j))
            write_snapshot(j)
    except Blocked:
        pass


def watch(root):
    root=Path(root)
    with lock(root/"supervisor.lock"),Journal(root) as j:
        try:
            with lock(MACHINE,wait=True):
                j.recover()
            if j.get("finished"):
                report(j)
                return 0
            server=LocalServer(root,read(root/"settings.json")["port"])
            url=server.start()
        except (OSError,Blocked,Invalid) as exc:
            j.set("blocker",str(exc))
            j.log("watchdog_blocked",dict(error=str(exc)))
            j.set("watch_ready",True)
            write_snapshot(j)
            return 78
        interrupted=[]
        def stop(signum,frame):
            interrupted.append(signum)
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        signal.signal(signal.SIGHUP,signal.SIG_IGN)
        with j.tx():
            j.set("url",url)
            j.set("dashboard_ready",True)
            j.set("guardian_pid",os.getpid())
            j.set("watch_ready",True)
            j.event("watchdog","ready",dict(url=url))
        child=None
        crashes=0
        last=0
        try:
            while True:
                if interrupted and j.get("requested")!="stop" and not j.get("finished"):
                    j.request("stop")
                if j.get("finished"):break
                if time.time()>=j.get("deadline",float("inf")) or j.get("requested")=="stop":
                    finish(j,"deadline" if j.get("requested")!="stop" else "operator stop")
                    break
                with (root/"worker.log").open("ab") as out:
                    child=subprocess.Popen(local_command("_worker",root),cwd=REPO,env=clean_env(),
                         stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                started=time.time()
                while child.poll() is None:
                    if interrupted and j.get("requested")!="stop" and not j.get("finished"):
                        j.request("stop")
                    now=time.time()
                    if now-last>=15:
                        heartbeat_snapshot(j)
                        last=now
                    if now>j.get("deadline",float("inf"))+10:
                        child.terminate()
                        break
                    if now-max(started,j.get("heartbeat",started))>600:
                        j.log("worker_unresponsive",dict(seconds=now-started),actor="watchdog")
                        child.terminate()
                        break
                    time.sleep(1)
                try:
                    code=child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    code=child.wait()
                child=None
                if code==0 and j.get("finished"):break
                if code==75 and j.get("pilot_interrupt") and not j.get("pilot_watchdog_exit"):
                    j.set("pilot_watchdog_exit",code)
                    j.log("deliberate_restart",dict(exit=code),actor="watchdog")
                    continue
                if code==78 or crashes>=5:
                    reason=j.get("blocker") or f"worker failed {crashes+1} times"
                    j.set("blocker",reason)
                    j.log("suspended",dict(reason=reason),actor="watchdog")
                    if j.get("start") is None:
                        break
                    # Never change the deadline or an already frozen candidate.
                    if not j.get("inactive"):j.set("inactive",dict(at=time.time(),reason=reason))
                    wait_until=min(time.time()+120,j.get("deadline"))
                    while time.time()<wait_until and j.get("requested")!="stop" and not interrupted:
                        time.sleep(2)
                    crashes=0
                    continue
                crashes=crashes+1 if time.time()-started<120 else 0
                j.log("restarting",dict(exit=code,attempt=crashes),actor="watchdog")
                time.sleep(min(30,2**crashes))
        finally:
            if child and child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            server.close()
            j.set("dashboard_ready",False)
            j.set("watch_ready",False)
            j.checkpoint()
            report(j)
        return 0 if j.get("finished") else 78
