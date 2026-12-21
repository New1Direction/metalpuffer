"""Time score-only replays and collect native stage samples without editing the evaluator."""

import argparse
from pathlib import Path
import subprocess
import gzip
import json
import sys
import tempfile
import time
import statistics as st

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "bench/head_to_head"))
import evaluate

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
        workers = [
            dict(zip(["start", "stop", "groups", *SLOTS], vals, strict=True)) for vals in lines
        ]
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
    n = lambda k: sum(x[k] for x in w)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("probe", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    for seed in range(265001, 265011):
        d = (a.baseline / str(seed)).resolve()
        rows = {}
        for name in ["clean", "trace"] if seed % 2 else ["trace", "clean"]:
            exe = a.probe if name == "trace" else ROOT / "bench/learning/build/queue"
            r = replay(exe.resolve(), d, a.output / f"{seed}-{name}.gz", seed, name == "trace")
            (a.output / f"{seed}-{name}.json").write_text(
                json.dumps(r, sort_keys=True, indent=2) + "\n"
            )
            rows[name] = r
        print(seed, *(round(rows[x]["total"] / 1e6, 3) for x in ["clean", "trace"]), flush=True)


def summarize(directory):
    def read(f):
        return json.loads(f.read_text())

    rows = []
    traces = []
    for seed in range(265001, 265011):
        c = read(directory / f"{seed}-clean.json")
        t = read(directory / f"{seed}-trace.json")
        traces.append(t)
        rows.append((c, t))
    # Never charge the one-time cost of running a new probe binary to the pre-existing queue.
    gap = st.median(max(t["main"] - t["popen"], 0) for t in traces)
    results = [
        partition(
            c,
            dict(t, main=t["popen"] + gap, probe_init=t["probe_init"] + t["main"] - t["popen"] - gap),
        )
        for c, t in rows
    ]
    med = lambda k: st.median(r[k] for r in results)
    total = sum(c["total"] for c, t in rows)
    print("Mean reconstructed wall ms, % of uninstrumented replays")
    for k in results[0]["timing"]:
        q = sum(r["timing"][k] for r in results)
        print(f"{k:16s} {q / 1e7:9.4f} {100 * q / total:8.4f}")
    for k in results[0]:
        if k not in ("seed", "timing"):
            print(k, med(k))
    print(
        "entry gap, fork span, totals ms",
        gap / 1e6,
        st.median(t["fork_span"] for t in traces) / 1e6,
        total / 1e7,
        st.median(c["total"] / 1e6 for c, t in rows),
        st.median(t["total"] / 1e6 for c, t in rows),
    )
    return results


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summarize(Path(sys.argv[2]))
    else:
        main()
