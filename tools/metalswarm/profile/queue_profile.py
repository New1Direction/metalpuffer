"""Time score-only replays and collect native stage samples without editing the evaluator."""

import argparse
import gzip
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "bench/head_to_head"))
import evaluate  # noqa: E402  # This program is launched from the frozen source tree.

SLOTS = "parse init load reset obs forward sample env finish report csv release enc proj rec head exp_time exp_n padded active expf tanhf".split()
clock = time.monotonic_ns


def replay(exe, d, dest, seed, trace):
    start = clock()
    with tempfile.TemporaryDirectory(prefix="h2h-eval-") as tmp:
        tmp = Path(tmp)
        args = [
            exe,
            "0",
            "10",
            "1024",
            tmp,
            "mpw:" + str(d / "net.mpw"),
            str(7000000 + seed),
            "32",
            "1",
        ]
        t0 = clock()
        with subprocess.Popen(
            args,
            cwd=ROOT,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if trace else None,
        ) as child:
            ready = clock()
            data, err = child.communicate(timeout=1500)
            assert child.returncode == 0 and len(data.splitlines()) == 256
        stop = clock()
        rows = []
        for i in range(0, 1024, 4):
            with (tmp / f"{i}.csv").open() as fp:
                group = evaluate.parse(fp, i)
            assert sorted(r[0] for r in group) == list(range(i, i + 4))
            rows.extend(group)
        parsed = clock()
        rows = sorted(rows)
        ordered = clock()
        result = evaluate.summarize(rows, 1024)
        summary = clock()
    clean = clock()
    body = evaluate.encode(rows)
    encoded = clock()
    zipdata = gzip.compress(body, mtime=0)
    gz = clock()
    dest.write_bytes(zipdata)
    written = clock()
    dig = evaluate.sha(dest)
    end = clock()
    assert (d / "episodes.csv.gz").read_bytes() == dest.read_bytes()
    out = dict(
        total=end - start,
        setup=t0 - start,
        native=stop - t0,
        popen=ready - t0,
        parse_files=parsed - stop,
        sort=ordered - parsed,
        summarize=summary - ordered,
        unlink=clean - summary,
        encode=encoded - clean,
        gzip=gz - encoded,
        write=written - gz,
        sha=end - written,
        sha256=dig,
        seed=seed,
        decisions=result["decisions"],
    )
    if trace:
        head, *lines = [list(map(int, line.split())) for line in err.decode().splitlines()]
        main, init, fork, fork_end, done, cost = head
        workers = [dict(zip(["start", "stop", "groups", *SLOTS], vals, strict=True)) for vals in lines]
        assert len(workers) == 10 and sum(r["groups"] for r in workers) == 256
        assert sum(x["active"] for x in workers) == result["decisions"]
        assert (
            t0
            < main
            <= init
            <= fork
            < min(x["start"] for x in workers)
            <= max(x["stop"] for x in workers)
            < done
            < stop
        )
        for w in workers:
            w["duration"] = w["stop"] - w["start"]
            w["start"] -= t0
            w["stop"] -= t0
        out.update(
            main=main - t0,
            probe_init=init - main,
            pre_fork=fork - init,
            fork_span=fork_end - fork,
            workers=workers,
            clock_ns=cost / 200000,
            exit=stop - done,
        )
    return out


def partition(c, t):
    # Estimate native costs from the trace and apportion uninstrumented wall time.
    w = t["workers"]

    def n(k):
        return sum(x[k] for x in w)

    dur = n("duration")
    ticks = t["clock_ns"]
    perstep = n("padded") / 4
    pieces = {k: n(k) for k in SLOTS[:16]}
    # One ordered timestamp per segment, four nested forward sections.
    for k in ["enc", "proj", "rec", "head", "obs", "env", "finish", "sample"]:
        pieces[k] = max(0, pieces[k] - ticks * perstep)
    pieces["forward"] -= 6 * ticks * perstep
    pieces["forward_other"] = max(
        0, pieces.pop("forward") - sum(pieces[k] for k in ["enc", "proj", "rec", "head"])
    )
    pieces["sample"] -= 2 * ticks * n("exp_n")
    pieces["exp"] = min(pieces["sample"], max(0, n("exp_time") / n("exp_n") - ticks) * n("active"))
    pieces["sample"] -= pieces["exp"]
    pieces["unassigned"] = max(0, dur - sum(n(k) for k in SLOTS[:12]))
    # Exclude the probe's timestamp calibration. Spawn: uninstrumented Popen duration
    # plus median executable entry gap estimated separately by the caller.
    gap = max(0, t["main"] - t["popen"])
    fork = max(0, min(x["start"] for x in w) - t["main"] - t["probe_init"])
    tail = t["native"] - max(x["stop"] for x in w)
    native = c["native"] - c["popen"] - gap - fork - tail
    assert native > 0
    weights = sum(pieces.values())
    result = {k: v * native / weights for k, v in pieces.items()}
    result.update(spawn=c["popen"] + gap, fork=fork, join=tail)
    result.update(
        {k: c[k] for k in "setup parse_files sort summarize unlink encode gzip write sha".split()}
    )
    assert abs(sum(result.values()) - c["total"]) < 2
    return dict(
        seed=c["seed"],
        timing=result,
        decisions=n("active"),
        padded=n("padded"),
        exp_calls=3 * n("active"),
        expf=n("expf"),
        tanhf=n("tanhf"),
        decisions_per_second_per_worker=c["decisions"] * 1e9 / c["total"] / 10,
        native_ns_per_decision=10 * c["native"] / c["decisions"],
        clock=ticks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("probe", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    data = {}
    for name in ("trace", "clean") if a.seed % 2 else ("clean", "trace"):
        exe = a.probe if name == "trace" else ROOT / "bench/learning/build/queue"
        data[name] = replay(exe.resolve(), a.trial, a.out / (name + ".csv.gz"), a.seed, name == "trace")
    data["partition"] = partition(data["clean"], data["trace"])
    (a.out / "profile.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
