"""Detached watchdog. No launch agents, login items or remote schedulers."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .common import (
    MACHINE,
    REPO,
    Blocked,
    Invalid,
    atomic,
    clean_env,
    lock,
    read,
    require,
    seal,
)
from .engine import finish, worker
from .report import report, stale, write_snapshot
from .server import LocalServer
from .store import Journal


def local_command(action, root):
    return [sys.executable, "-B", "-m", "tools.metalswarm", action, "--root", str(root)]


def spawn_watch(root):
    root = Path(root)
    with (root / "guardian.log").open("ab") as log:
        p = subprocess.Popen(
            local_command("_keeper", root),
            cwd=REPO,
            env=clean_env(),
            close_fds=True,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return p


def keeper(root, *, drill=False):
    """Small outer process. A cleanly suspended watchdog is never mistaken for a crash.

    This runs in the local login session. It does not install a login item or change
    any OS setting. In a fault drill the monitored program can only touch a new,
    disposable test journal, and cannot start a model, server or trainer.
    """
    root = Path(root)
    with lock(root / "keeper.lock"), Journal(root) as j:
        if drill:
            require(j.get("fault_only") and not (root / "settings.json").exists(), "fault journal only")
        else:
            require(
                (root / "settings.json").is_file() and not j.get("fault_only"), "missing campaign settings"
            )
        previous = []
        terminating = []
        child = None

        def shutdown(signum, frame):
            terminating.append(signum)
            if child is not None and child.poll() is None:
                child.terminate()

        if not drill:
            signal.signal(signal.SIGTERM, shutdown)
            signal.signal(signal.SIGINT, shutdown)
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        j.set("keeper_pid", os.getpid())
        try:
            while True:
                # If a watchdog was killed while it owned a live worker, do not touch
                # running rows. The worker will detach at its next heartbeat.
                with lock(j.root / "worker.lock", wait=True):
                    pass
                if terminating:
                    if not j.get("finished") and j.get("requested") != "stop":
                        j.request("stop")
                    finish(j, "operator stop")
                    if not drill:
                        report(j)
                    return 0
                if drill:
                    cmd = [sys.executable, "-B", "-m", "tools.metalswarm.faults", "monitor", str(root)]
                else:
                    cmd = local_command("_watch", root)
                with (root / "watch.log").open("ab") as log:
                    child = subprocess.Popen(
                        cmd,
                        cwd=REPO,
                        env=clean_env(),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                result = child.wait()
                pid = child.pid
                child = None
                if result in (0, 78):
                    return result
                with j.tx():
                    j.set("dashboard_ready", False)
                    j.set("watch_ready", False)
                    j.event("keeper", "watchdog_exit", dict(code=result, pid=pid))
                    if result == 76 and j.get("pilot_interrupt") and j.get("pilot_watchdog_exit") == 75:
                        j.set("pilot_watchdog_recovered", dict(pid=pid, exit=result, at=time.time()))
                now = time.time()
                previous = [t for t in previous if t > now - 600] + [now]
                if len(previous) > 5:
                    if drill or not j.get("start"):
                        j.set("blocker", "watchdog crash loop, see watch.log")
                        return 78
                    j.log("watchdog_backoff", dict(crashes=len(previous)), actor="keeper")
                    time.sleep(max(0, min(60, j.get("deadline") - now)))
                elif result != 76 and not drill:
                    time.sleep(min(10, 2 ** (len(previous) - 1)))
        finally:
            if child and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            j.set("keeper_pid", None)


def launch(root, settings):
    root = Path(root).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lock(root / "launch.lock"):
        with Journal(root, create=True) as j:
            if j.get("finished"):
                raise Blocked("this campaign is closed, use a new directory")
            # An existing supervisor owns the same root. Do not spawn another.
            try:
                with lock(root / "keeper.lock"), lock(root / "supervisor.lock"):
                    pass
            except Blocked:
                return dict(
                    state=j.get("phase"),
                    dashboard=j.get("url") if j.get("dashboard_ready") else None,
                    existing=True,
                    started=j.get("start"),
                    reason=j.get("blocker"),
                )
            file = root / "settings.json"
            if not file.exists():
                seal(file, settings)
            elif read(file) != settings and j.get("start") is None:
                require(j.get("model") is None, "model already established")
                atomic(file, settings, mode=0o400)
            elif read(file) != settings:
                raise Invalid("frozen campaign settings cannot be changed")
            require(j.get("requested") != "stop", "stopped campaign")
            j.set("watch_ready", False)
            j.set("host_ready", False)
            j.set("dashboard_ready", False)
            j.set("blocker", None)
            j.set("phase", j.get("phase", "setup"))
            child = spawn_watch(root)
            until = time.monotonic() + 25
            while child.poll() is None and time.monotonic() < until:
                if j.get("watch_ready") and j.get("host_ready"):
                    break
                if j.get("blocker") and not j.get("host_ready"):
                    break
                time.sleep(0.1)
            if j.get("blocker") and not j.get("host_ready"):
                raise Blocked(j.get("blocker"))
            if not (j.get("watch_ready") and j.get("host_ready") and j.get("dashboard_ready")):
                raise Blocked(
                    "watchdog or M4 prerequisites unconfirmed, inspect guardian.log and worker.log"
                )
            return dict(
                state=j.get("phase"),
                dashboard=j.get("url"),
                pid=child.pid,
                started=j.get("start"),
                message="Supervisor ready. The clock requires a successful pilot and active fleet.",
            )


def worker_entry(root):
    try:
        worker(root)
    except (Blocked, Invalid) as exc:
        with Journal(root) as j:
            j.set("blocker", str(exc))
            j.log("blocked", dict(reason=str(exc)))
        return 78
    except BaseException as exc:
        traceback.print_exc()
        with Journal(root) as j:
            j.log("supervisor_crash", dict(error=str(exc), type=type(exc).__name__))
        return 70
    return 0


def heartbeat_snapshot(j):
    # Do not run git, hash files or rebuild dashboard snapshots while the timed lane is occupied.
    try:
        with lock(MACHINE):
            j.set("stale", stale(j))
            write_snapshot(j)
    except Blocked:
        pass


def watch(root):
    root = Path(root)
    with lock(root / "supervisor.lock"), Journal(root) as j:
        try:
            with lock(j.root / "worker.lock", wait=True), lock(MACHINE, wait=True):
                j.recover()
            if j.get("finished"):
                report(j)
                return 0
            server = LocalServer(root, read(root / "settings.json")["port"])
            url = server.start()
        except (OSError, Blocked, Invalid) as exc:
            j.set("blocker", str(exc))
            j.log("watchdog_blocked", dict(error=str(exc)))
            j.set("watch_ready", True)
            write_snapshot(j)
            return 78
        interrupted = []

        def stop(signum, frame):
            interrupted.append(signum)

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        with j.tx():
            j.set("url", url)
            j.set("dashboard_ready", True)
            j.set("guardian_pid", os.getpid())
            j.set("watch_ready", True)
            j.event("watchdog", "ready", dict(url=url))
        child = None
        crashes = 0
        last = 0
        try:
            while True:
                if interrupted and j.get("requested") != "stop" and not j.get("finished"):
                    j.request("stop")
                if j.get("finished"):
                    break
                if time.time() >= j.get("deadline", float("inf")) or j.get("requested") == "stop":
                    finish(j, "deadline" if j.get("requested") != "stop" else "operator stop")
                    break
                with (root / "worker.log").open("ab") as out:
                    child = subprocess.Popen(
                        local_command("_worker", root),
                        cwd=REPO,
                        env=clean_env(),
                        stdin=subprocess.DEVNULL,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                started = time.time()
                while child.poll() is None:
                    if interrupted and j.get("requested") != "stop" and not j.get("finished"):
                        j.request("stop")
                    now = time.time()
                    if now - last >= 15:
                        heartbeat_snapshot(j)
                        last = now
                    if now > j.get("deadline", float("inf")) + 10:
                        child.terminate()
                        break
                    if now - max(started, j.get("heartbeat", started)) > 600:
                        j.log("worker_unresponsive", dict(seconds=now - started), actor="watchdog")
                        child.terminate()
                        break
                    time.sleep(1)
                try:
                    code = child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    code = child.wait()
                child = None
                if code == 0 and j.get("finished"):
                    break
                if code == 75 and j.get("pilot_interrupt") and not j.get("pilot_watchdog_exit"):
                    j.set("pilot_watchdog_exit", code)
                    j.log("deliberate_restart", dict(exit=code), actor="watchdog")
                    if j.get("keeper_pid") == os.getppid():
                        # The outer monitor must replace the actual watchdog, including
                        # rebinding the loopback listener, before the pilot can pass.
                        os._exit(76)
                    raise Invalid("pilot requires the outer monitor")
                if code == 78 or crashes >= 5:
                    reason = j.get("blocker") or f"worker failed {crashes + 1} times"
                    j.set("blocker", reason)
                    j.log("suspended", dict(reason=reason), actor="watchdog")
                    if j.get("start") is None:
                        break
                    # Never change the deadline or an already frozen candidate.
                    if not j.get("inactive"):
                        j.set("inactive", dict(at=time.time(), reason=reason))
                    wait_until = min(time.time() + 120, j.get("deadline"))
                    while time.time() < wait_until and j.get("requested") != "stop" and not interrupted:
                        time.sleep(2)
                    crashes = 0
                    continue
                crashes = crashes + 1 if time.time() - started < 120 else 0
                j.log("restarting", dict(exit=code, attempt=crashes), actor="watchdog")
                time.sleep(min(30, 2**crashes))
        finally:
            if child and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            server.close()
            j.set("dashboard_ready", False)
            j.set("watch_ready", False)
            j.checkpoint()
            report(j)
        return 0 if j.get("finished") else 78
