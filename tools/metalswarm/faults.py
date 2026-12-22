"""Deliberate integrity and crash drills. Uses a disposable journal, never the live trials."""

from __future__ import annotations

import gzip
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path

from .common import DAY, REPO, Invalid, clean_env, read, require, seal, strict_loads
from .store import Journal
from .validate import episode_bytes, episodes, freshness, metrics, seed_check


def victim(role, root):
    with Journal(root) as j:
        if role == "worker":
            job = j.claim()
            require(job and job["name"] == "recoverable", "claim failed")
            print(job["lease"], flush=True)
        else:
            j.begin(1)
            j.beat()
            print("reserved", flush=True)
        signal.pause()


def interrupt(role, root, out):
    cmd = [sys.executable, "-m", "tools.metalswarm.faults", role, str(root)]
    with (out / (role + ".log")).open("xb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO,
            env=clean_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            start_new_session=True,
        )
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                require(selector.select(10), role + " startup timeout (10 s)")
            token = proc.stdout.readline().decode().strip()
            require(token, role + " failed before reservation")
            proc.kill()
            rc = proc.wait(timeout=10)
            require(rc == -signal.SIGKILL, role + " was not killed")
            return token
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


def monitor_victim(root):
    """Terminate only this test process once, immediately after durable reservation."""
    with Journal(root) as j:
        require(j.get("fault_only") and not (root / "settings.json").exists(), "wrong monitor test root")
        if not j.get("monitor_dead"):
            j.begin(1)
            with j.tx():
                j.set("monitor_dead", os.getpid())
                j.event("test", "interrupt_monitor", dict(pid=os.getpid()))
            os.kill(os.getpid(), signal.SIGKILL)
        j.recover()
        j.set("replacement_monitor", os.getpid())
        j.checkpoint()


def monitor_drill(out):
    from .supervisor import keeper

    folder = out / "monitor-journal"
    start = time.time()
    with Journal(folder, create=True) as j:
        j.set("start", start)
        j.set("deadline", start + DAY)
        j.set("fault_only", True)
        j.plan("deliberate-crash", [dict(seed=42, arm="baseline", revision="fault")])
    require(keeper(folder, drill=True) == 0, "watchdog recovery failed")
    with Journal(folder) as j:
        first, after = j.get("monitor_dead"), j.get("replacement_monitor")
        require(
            first and after and first != after and j.get("deadline") == start + DAY,
            "dead supervisor not replaced",
        )
        require(
            j.results("deliberate-crash")[0]["state"] == "failed"
            and j.one("SELECT COUNT(*) AS n FROM launches")["n"] == 1,
            "interrupted launch replaced",
        )
        event = j.one("SELECT * FROM events WHERE kind='watchdog_exit'")
        require(
            event and __import__("json").loads(event["detail"])["code"] == -signal.SIGKILL,
            "missing crash event",
        )
        return dict(
            signal="SIGKILL",
            old_pid=first,
            replacement_pid=after,
            deadline_unchanged=True,
            reserved_result="failed",
            launch_count=1,
            chain=j.chain(),
        )


def crash_drill(out):
    root = out / "fault-journal"
    now = time.time()
    with Journal(root, create=True) as j:
        with j.tx():
            j.set("start", now)
            j.set("deadline", now + DAY)
            j.event("test", "drill_only", dict(note="no actual training or inference"))
        j.enqueue("recoverable", "drill", "validation", {})
        j.plan("drill", [dict(seed=42, arm="baseline", revision="drill")])
    token = interrupt("worker", root, out)
    with Journal(root) as j:
        j.recover()
        require(j.one("SELECT state FROM jobs")["state"] == "ready", "lease not recovered")
        replacement = j.claim()
        require(replacement and replacement["lease"] != token, "old worker still controls lease")
        try:
            j.settle(token, {"bad": True})
        except Invalid as exc:
            stale = str(exc)
        else:
            raise Invalid("expired worker accepted")
        j.settle(replacement["lease"], {"drill": True})
    require(interrupt("supervisor", root, out) == "reserved", "no reservation")
    with Journal(root) as j:
        j.recover()
        j.recover()
        require(j.get("deadline") == now + DAY and j.get("start") == now, "deadline moved")
        (result,) = j.results("drill")
        require(result["state"] == "failed", "lost interrupted launch")
        require(j.claim() is None, "completed worker redelivered")
        try:
            j.begin(1)
        except Invalid as exc:
            relaunch = str(exc)
        else:
            raise Invalid("duplicate launch")
        j.checkpoint()
        return dict(
            worker_signal="SIGKILL",
            lease_rejected=stale,
            recovered_jobs=1,
            supervisor_signal="SIGKILL",
            launch_state=result["state"],
            relaunch_rejected=relaunch,
            deadline_unchanged=True,
            chain=j.chain(),
            repeated_restart=True,
        )


def verify_recovery(root, verdict, *, watchdog=False):
    """Read the checkpoint, crash trace and retained launch after all test workers have left."""
    root = Path(root)
    checkpoint = read(root / "checkpoint.json")
    with Journal(root, readonly=True) as j:
        events = j.rows("SELECT seq,kind,detail FROM events ORDER BY seq")

        def details(kind):
            return [strict_loads(r["detail"]) for r in events if r["kind"] == kind]

        kind = "deliberate-crash" if watchdog else "drill"
        slots = j.results(kind)
        require(
            checkpoint["event"] == dict(hash=verdict["chain"], seq=events[-1]["seq"])
            and j.chain() == verdict["chain"]
            and j.get("start") == checkpoint["start"]
            and j.get("deadline") == checkpoint["deadline"] == j.get("start") + DAY
            and verdict["deadline_unchanged"] is True
            and details("recovered") == [dict(deadline=j.get("deadline"))] * (1 if watchdog else 3)
            and details("launch") == [dict(group=kind, id=1)]
            and details("interrupted_launch") == [dict(id=1)]
            and len(slots) == j.one("SELECT COUNT(*) n FROM launches")["n"] == 1
            and slots[0]["state"] == "failed"
            and slots[0]["error"] == "interrupted after reservation"
            and not j.one("SELECT id FROM inference"),
            "interruption or deadline evidence differs",
        )
        if watchdog:
            require(
                j.get("fault_only") is True
                and j.get("monitor_dead") == verdict["old_pid"]
                and j.get("replacement_monitor") == verdict["replacement_pid"]
                and verdict["old_pid"] != verdict["replacement_pid"]
                and verdict["signal"] == "SIGKILL"
                and verdict["reserved_result"] == "failed"
                and verdict["launch_count"] == 1
                and details("watchdog_exit") == [dict(pid=verdict["old_pid"], code=-signal.SIGKILL)]
                and details("interrupt_monitor") == [dict(pid=verdict["old_pid"])],
                "watchdog replacement evidence differs",
            )
        else:
            require(
                verdict["recovered_jobs"] == 1
                and verdict["launch_state"] == "failed"
                and verdict["repeated_restart"] is True
                and verdict["worker_signal"] == verdict["supervisor_signal"] == "SIGKILL"
                and verdict["lease_rejected"] == "expired or stale lease"
                and verdict["relaunch_rejected"] == "cannot relaunch"
                and details("claimed") == [dict(id=1, attempt=1), dict(id=1, attempt=2)]
                and details("lease_expired") == [dict(id=1, state="ready")]
                and details("job_done") == [dict(id=1, result=dict(drill=True))]
                and j.rows("SELECT name,state,attempts FROM jobs")
                == [dict(name="recoverable", state="done", attempts=2)],
                "lease or worker recovery evidence differs",
            )
    return True


def verify_drill(source, out, *, separate_monitor=None):
    """Reconstruct all five corruptions and validate both journals without starting processes."""
    source, out = Path(source), Path(out)
    report = read(out / "verdict.json")
    monitor = Path(separate_monitor) if separate_monitor else out
    if separate_monitor:
        require("monitor" not in report, "duplicate watchdog test")
        report["monitor"] = read(monitor / "verdict.json")
    require(report["passed"] is True, "failed drill")
    verify_recovery(out / "fault-journal", report["crash"])
    verify_recovery(monitor / "monitor-journal", report["monitor"], watchdog=True)
    observed = {}

    def reject(label, operation):
        try:
            operation()
        except Invalid as exc:
            observed[label] = str(exc)
        else:
            raise Invalid("negative control unexpectedly accepted " + label)

    raw = episode_bytes(source / "episodes.csv.gz").splitlines(keepends=True)
    episodes(source / "episodes.csv.gz")
    for label, lines in (("missing episode", raw[:-1]), ("duplicate lane", raw[:2] + raw[1:2] + raw[3:])):
        file = out / (label.replace(" ", "-") + ".csv.gz")
        with gzip.open(file, "rb") as f:
            require(f.read(1 << 20) == b"".join(lines), "changed corruption fixture")
        reject(label, lambda: episodes(file))
    case = read(source / "result.json")
    stale = out / "stale"
    command = read(stale / "command.json")
    seed_check(command, case, case["training_seed"])
    reject("different seed", lambda: seed_check(command, case, case["training_seed"] + 1))
    reject("stale output", lambda: freshness(stale, (stale / "command.json").stat().st_mtime_ns + 1))
    training = [strict_loads(line) for line in (source / "train.jsonl").read_bytes().splitlines()]
    metrics(training)
    training[-1]["pg_loss"] = float("nan")
    reject("nonfinite metric", lambda: metrics(training))
    require(observed == report["invalid"], "negative-control rejection changed")
    return report


def verify_pilot_drill(j):
    report = verify_drill(j.get("release")[1]["command"][3], j.get("fault_dir"))
    require(report == j.get("fault_drill"), "different pilot fault evidence")
    return True


def drill(source, out):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = episode_bytes(source / "episodes.csv.gz").splitlines(keepends=True)
    episodes(source / "episodes.csv.gz")
    records = [__import__("json").loads(x) for x in (source / "train.jsonl").read_bytes().splitlines()]
    metrics(records)
    results = {}

    def reject(label, func):
        try:
            func()
        except Invalid as exc:
            results[label] = str(exc)
        else:
            raise Invalid(f"invalid case accepted: {label}")

    for label, changed in (
        ("missing episode", rows[:-1]),
        ("duplicate lane", rows[:2] + rows[1:2] + rows[3:]),
    ):
        name = out / (label.replace(" ", "-") + ".csv.gz")
        seal(name, gzip.compress(b"".join(changed), mtime=0))
        reject(label, lambda: episodes(name))
    recorded = read(source / "result.json")
    cmd = dict(MP_NO_PSO_CACHE=1, eval_seed=recorded["seed"])
    seed_check(cmd, recorded, recorded["training_seed"])
    reject("different seed", lambda: seed_check(cmd, recorded, recorded["training_seed"] + 1))
    stale = out / "stale"
    stale.mkdir()
    seal(stale / "command.json", cmd)
    reject("stale output", lambda: freshness(stale, time.time_ns() + 1))
    records[-1]["pg_loss"] = float("nan")
    reject("nonfinite metric", lambda: metrics(records))
    crashed = crash_drill(out)
    monitored = monitor_drill(out)
    report = dict(
        kind="fault injection, excluded from science",
        invalid=results,
        monitor=monitored,
        crash=crashed,
        passed=len(results) == 5 and crashed["deadline_unchanged"],
    )
    seal(out / "verdict.json", report)
    return report


if __name__ == "__main__":
    require(len(sys.argv) == 3 and sys.argv[1] in ("worker", "supervisor", "monitor"), "drill child only")
    if sys.argv[1] == "monitor":
        monitor_victim(Path(sys.argv[2]))
    else:
        victim(sys.argv[1], Path(sys.argv[2]))
