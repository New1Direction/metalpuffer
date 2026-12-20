"""Synchronous checkpoint observer. No retrospective checkpoint clock reconstruction."""

from __future__ import annotations

import contextlib
import csv
import gzip
import io
import json
import math
import os
import selectors
import signal
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

from common import BUILD, ROOT, XP, dump, require, sha
from design import P, boundaries, cmd, mode, source_file
from evaluate import convert_matched, score
from power import metrics, ns
from policy_trace import inspect

sys.path.insert(0, str(XP))
from runner import upstream  # noqa: E402


def clean(text, work):
    return (
        text.replace(str(work), "$RUN")
        .replace(str(ROOT), "$REPO")
        .replace(str(Path.home()), "$HOME")
    )


def pack(target, text):
    target.write_bytes(gzip.compress(text.encode(), compresslevel=6, mtime=0))


def export(j, work, steps):
    c = j["config"]
    src = source_file(j, work, steps)
    require(src.is_file() and src.stat().st_size, "missing weights at " + str(steps))
    if j["backend"] == "metal":
        policy = work / f"{steps}.mpw"
        subprocess.run(
            [ROOT / "metalpuffer", "--convert", src, policy],
            cwd=ROOT,
            capture_output=True,
            check=True,
            timeout=120,
        )
        kind = "mpw"
        if mode(j) == "matched":
            raw = convert_matched(policy, c["hidden"], c["layers"])
            policy = work / f"{steps}.bin"
            policy.write_bytes(raw)
            kind = "puffer"
    else:
        kind, policy = "puffer", src
    data = policy.read_bytes()
    if kind == "puffer":
        require(
            len(data) == 4 * (118 * 32 + 4 * 32 + 3 * 32 * 32 * c["layers"]),
            "unexpected Puffer model",
        )
    require(
        all(
            math.isfinite(v)
            for (v,) in struct.iter_unpack("<f", data[128 if kind == "mpw" else 0 :])
        ),
        "nonfinite exported weights",
    )
    return kind, policy, src


def checkpoint(record, work, steps, wall=True):
    j = record["job"]
    start = ns()
    kind, policy, src = export(j, work, steps)
    exported = ns()
    n = P["final_episodes"] if steps == j["steps"] else P["intermediate_episodes"]
    target = work / f"{steps}.csv.gz"
    obs = score(
        f"{kind}:{policy}",
        j["eval_seed"],
        n,
        layers=j["config"]["layers"],
        output=target,
    )
    end = ns()
    item = dict(
        obs,
        steps=steps,
        ceiling=next(b for b in j["budgets"] if b // P["batch"] * P["batch"] == steps),
        train_s=record["active_s"],
        format=kind,
        sha256=sha(policy),
        native_sha256=sha(src),
        export_s=(exported - start) * 1e-9,
        evaluation_s=(end - exported) * 1e-9,
    )
    if wall:
        item.update(verified_ns=end, verified_s=(end - record["launch_ns"]) * 1e-9)
    record["checkpoints"].append(item)


def observe(p, event_fd, ack_fd, record, work):
    thermal = record["job"]["phase"] == "thermal"
    start = last = None
    pending = b""
    with selectors.DefaultSelector() as selector:
        selector.register(event_fd, selectors.EVENT_READ)
        while True:
            now = ns()
            left = P["process_timeout_seconds"] - (now - record["launch_ns"]) * 1e-9
            if start is not None:
                left = min(
                    left,
                    P["training_timeout_seconds"]
                    - record["active_s"]
                    - (now - start) * 1e-9,
                )
            if left <= 0 or not selector.select(left):
                raise TimeoutError("process or active training limit")
            block = os.read(event_fd, 65536)
            if not block:
                break
            pending += block
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                tag, it, tick, rss, footprint = line.decode().split()
                it, tick = int(it), int(tick)
                require(
                    tick >= record["launch_ns"] and (last is None or tick >= last),
                    "clock reversal",
                )
                last = tick
                record["events"].append([tag, it, tick, int(rss), int(footprint)])
                steps = it * P["batch"]
                if tag == "E":
                    record["entry_ns"] = tick
                elif tag == "I":
                    record["init_ns"] = start = tick
                elif tag == "G":
                    # GPU done. Waiting for the outstanding CPU gradient remains
                    # inside the active segment ending at C.
                    require(start is not None, "GPU fence outside active region")
                elif tag == "C":
                    require(
                        start is not None and tick > start, "missing training boundary"
                    )
                    record["active_s"] += (tick - start) * 1e-9
                    record["segments"].append(
                        dict(
                            steps=steps,
                            from_ns=start,
                            done_ns=tick,
                            train_s=record["active_s"],
                        )
                    )
                    start = None
                elif tag == "S":
                    seg = record["segments"][-1]
                    require(steps == seg["steps"], "mismatched save")
                    seg.update(saved_ns=tick, save_s=(tick - seg["done_ns"]) * 1e-9)
                    if not thermal:
                        checkpoint(record, work, steps)
                    os.write(ack_fd, b"+")
                elif tag == "R":
                    seg = record["segments"][-1]
                    require(
                        seg["steps"] == steps and start is None, "unexpected resume"
                    )
                    seg["resume_ns"] = start = tick
                elif tag == "D":
                    record["finish_ns"] = tick
                    start = None
                else:
                    raise ValueError("unexpected event")
    require(not pending, "incomplete event")
    return p.wait(
        timeout=max(
            1, P["process_timeout_seconds"] - (ns() - record["launch_ns"]) * 1e-9
        )
    )


def wait_trainer(record, work, profile=False):
    j = record["job"]
    args, cwd = cmd(j, work)
    record["command"] = [clean(x, work) for x in args]
    record["cwd"] = clean(str(cwd), work)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "H2H_"))}
    env["H2H_BOUNDARIES"] = ",".join(map(str, boundaries(j)))
    if j["backend"] == "metal":
        env.update(MP_NO_PSO_CACHE="1", H2H_LIBM=str(BUILD / "libm.bin"))
    else:
        env["CUDA_CACHE_DISABLE"] = "1"
    if j["phase"] == "thermal":
        env["H2H_THERMAL"] = "1"
    if profile:
        env["MP_PROFILE_KERNELS"] = "1"
    record["environment"] = {
        k: clean(v, work)
        for k, v in env.items()
        if k.startswith(("H2H_", "MP_", "CUDA_CACHE_"))
    }
    event_read, event_write = os.pipe()
    ack_read, ack_write = os.pipe()
    env.update(H2H_PIPE=str(event_write), H2H_ACK=str(ack_read))
    with (work / "output.log").open("wb") as log:
        record["launch_ns"] = ns()
        try:
            p = subprocess.Popen(
                args,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                pass_fds=(event_write, ack_read),
                start_new_session=True,
            )
        finally:
            os.close(event_write)
            os.close(ack_read)
        try:
            record["returncode"] = observe(p, event_read, ack_write, record, work)
        finally:
            os.close(event_read)
            os.close(ack_write)
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
            record["exit_ns"] = ns()
            record["returncode"] = p.returncode
    require(p.returncode == 0, f"trainer exit {p.returncode}")
    require("finish_ns" in record, "no finish signal")
    seg = record["segments"]
    require(
        [x["steps"] for x in seg] == [i * P["batch"] for i in boundaries(j)],
        "incomplete cadence",
    )
    require(record["active_s"] <= P["training_timeout_seconds"], "training timeout")
    record["cold_s"] = (record["exit_ns"] - record["launch_ns"]) * 1e-9
    record["launch_s"] = (record["entry_ns"] - record["launch_ns"]) * 1e-9
    record["init_s"] = (record["init_ns"] - record["entry_ns"]) * 1e-9
    record["teardown_s"] = (record["exit_ns"] - seg[-1]["resume_ns"]) * 1e-9
    events = record["events"]
    record["cpu_fence_s"] = (
        sum(events[i + 1][2] - e[2] for i, e in enumerate(events) if e[0] == "G") * 1e-9
    )
    record["checkpoint_s"] = sum(x.get("save_s", 0) for x in seg)
    record["pause_s"] = sum(x["resume_ns"] - x["done_ns"] for x in seg) * 1e-9
    record["rss_bytes"] = max(x[3] for x in record["events"])
    record["footprint_bytes"] = max(x[4] for x in record["events"]) or None
    record["sps"] = j["steps"] / record["active_s"]
    record["steady_sps"] = (j["steps"] - seg[0]["steps"]) / (
        record["active_s"] - seg[0]["train_s"]
    )
    require(
        abs(
            record["cold_s"]
            - sum(
                record[k]
                for k in ("launch_s", "init_s", "active_s", "pause_s", "teardown_s")
            )
        )
        < 1e-6,
        "unbalanced clocks",
    )


def native_log(record, work, out):
    j = record["job"]
    output = clean((work / "output.log").read_text(errors="replace"), work)
    (out / "process.log").write_text(output)
    if j["backend"] == "metal":
        raw = (work / "train.jsonl").read_text()
        pack(out / "train.jsonl.gz", raw)
        rows = [json.loads(line) for line in raw.splitlines()]
        require(
            [r["steps"] for r in rows]
            == list(range(P["batch"], j["steps"] + 1, P["batch"])),
            "missing or reordered metrics",
        )
        require(
            all(math.isfinite(v) for r in rows for v in r.values()),
            "nonfinite training log",
        )
        require(
            "NaNs=NO" in output or "NaNs=NO" in output.replace(" ", ""),
            "missing clean final report",
        )
        points = [(r["steps"], r["elapsed_s"], r["ep_return"]) for r in rows]
        record["last_log"] = rows[-1]
    else:
        raw = (work / "logs/breakout" / f"{j['id']}.ini").read_text()
        pack(out / "train.ini.gz", clean(raw, work))
        require(
            not upstream.resolved_mismatches(cmd(j, work)[0], raw),
            "upstream silently changed a flag",
        )
        tail = raw.split("[metrics]")[-1]
        logged = {}
        for line in tail.splitlines():
            if "=" in line:
                k, _, v = line.partition("=")
                logged[k.strip()] = [float(x) for x in v.split(",") if x.strip()]
        require(
            all(math.isfinite(v) for val in logged.values() for v in val),
            "nonfinite CUDA metrics",
        )
        points = list(
            zip(
                map(int, logged["agent_steps"]),
                logged["uptime"],
                logged["env/score"],
                strict=True,
            )
        )
        require(points and points[-1][0] == j["steps"], "wrong CUDA total steps")
        record["last_log"] = {k: v[-1] for k, v in logged.items() if v}
    record["log_crossings"] = {}
    for threshold in P["thresholds"]:
        for steps, elapsed, value in points:
            if value >= threshold:
                pauses = sum(
                    s["resume_ns"] - s["done_ns"]
                    for s in record["segments"]
                    if s["steps"] < steps
                    or (
                        s["steps"] == steps
                        and (steps < j["steps"] or j["backend"] == "cuda")
                    )
                )
                record["log_crossings"][str(threshold)] = {
                    "steps": steps,
                    "raw_s": elapsed,
                    "active_s": elapsed - pauses * 1e-9,
                    "value": value,
                }
                break
    record["nonfinite"] = False


def archive(record, work, out, validate=False):
    j = record["job"]
    require(len(record["checkpoints"]) == len(j["budgets"]), "missing evaluations")
    with zipfile.ZipFile(
        out / "evidence.zip", "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for item in record["checkpoints"]:
            steps = item["steps"]
            src = source_file(j, work, steps)
            ext = "bin" if item["format"] == "puffer" else "mpw"
            policy = (work / f"{steps}.{ext}") if j["backend"] == "metal" else src
            require(
                sha(src) == item["native_sha256"] and sha(policy) == item["sha256"],
                "weights changed",
            )
            for f in (policy, work / f"{steps}.csv.gz"):
                z.writestr(
                    f"{steps}.{ext}" if f == policy else f"{steps}.csv.gz",
                    f.read_bytes(),
                )
            if steps == j["steps"] and j["backend"] == "metal":
                z.writestr("native.ck", src.read_bytes())
    if validate:
        try:
            record["inference"] = inspect(j, src, policy, item["format"])
        except Exception as exc:
            record["inference"] = {"pass": False, "error": clean(str(exc), work)}
            if isinstance(exc, subprocess.CalledProcessError):
                record["inference"]["stderr"] = clean(str(exc.stderr)[-800:], work)
    record.update(complete=True, archive_sha256=sha(out / "evidence.zip"))
    dump(out / "run.json", record)


def resources(record, headers, rows, out):
    a, b = record["launch_ns"], record["exit_ns"]
    part = [x for x in rows if a - 500_000_000 <= x[0] <= b + 500_000_000]
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(part)
    pack(out / "sensor.csv.gz", stream.getvalue())
    record["power"] = metrics(part, record)
    dump(out / "run.json", record)


def failure(record, exc, work, out):
    record["complete"] = False
    record["error"] = clean(f"{type(exc).__name__} {exc}", work)
    if isinstance(exc, subprocess.CalledProcessError):
        record["stderr"] = clean(str(exc.stderr)[-800:], work)
    if "nonfinite" in record["error"].lower():
        record["nonfinite"] = True
    if (work / "output.log").exists():
        output = clean((work / "output.log").read_text(errors="replace"), work)
        (out / "process.log").write_text(output)
        if "NaN detected" in output or "NaNs=YES" in output:
            record["nonfinite"] = True
    dump(out / "run.json", record)


def run_one(j, path, work, validate=False, profile=False):
    out = path / j["id"]
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=False)
    record = {
        "job": j,
        "complete": False,
        "events": [],
        "segments": [],
        "checkpoints": [],
        "active_s": 0.0,
    }
    dump(out / "run.json", record)
    try:
        wait_trainer(record, work, profile=profile)
        native_log(record, work, out)
        if j["phase"] != "thermal":
            archive(record, work, out, validate)
    except Exception as exc:
        failure(record, exc, work, out)
    return record


def thermal_final(record, path, work):
    j = record["job"]
    out = path / j["id"]
    if record.get("error"):
        return
    try:
        checkpoint(record, work, j["steps"], wall=False)
        archive(record, work, out, True)
    except Exception as exc:
        failure(record, exc, work, out)
