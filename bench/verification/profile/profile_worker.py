"""Estimate component wall time and worker rates of the fixed-protocol CPU path."""

from pathlib import Path
import sys, subprocess, time, gzip, tempfile, json
from statistics import median
from build_profile import make, replace
from profile_queue import SLOTS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import RECORD
from oracle import evaluate, dump, require

src = Path(__file__).resolve().parents[1]


def compile_probe(out, exe):
    make(out)
    xp = src.parent / "cross-platform"
    s = '#define _DARWIN_C_SOURCE\n#include "probe.h"\nProfile pm;\n' + (src / "worker.c").read_text()
    s = replace(
        s,
        "    int started = 0, rc = 0;",
        """    uint64_t fork_at=stamp();
    Profile* data=mmap(NULL,32*sizeof(Profile),PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANON,-1,0);
    if(data==MAP_FAILED)return 3;
    int started = 0, rc = 0;""",
    )
    s = replace(s, "    if (argc != 4)", "    uint64_t entry=stamp(); if (argc != 4)")
    s = replace(
        s,
        "if (!pid) _exit(work(s, argv[1], seed));",
        """if (!pid) {
            pm.begin=stamp();
            int rc=work(s, argv[1], seed);
            pm.end=stamp();
            data[i]=pm;
            _exit(rc);
        }""",
    )
    s = replace(s, "    while (started)", "    uint64_t fork_end=stamp(); while (started)")
    s = replace(
        s,
        "    munmap(s, sizeof(*s));",
        """    fprintf(stderr,"%llu %llu %llu %llu\\n",entry,fork_at,fork_end,(unsigned long long)stamp());
    for(int i=0;i<count;i++){
        fprintf(stderr,"%llu %llu %llu",data[i].begin,data[i].end,data[i].groups);
        for(unsigned j=0;j<TOTAL;j++)fprintf(stderr," %llu",data[i].slots[j]);
        fprintf(stderr,"\\n");
    }
    munmap(s, sizeof(*s));""",
    )
    new = '#include "policy.h"' in s
    if new:
        h = (src / "policy.h").read_text()
        projection = "projection(" if "        projection(" in h else "mp_infer_gemm4_neon(n->W_blk"
        for before, seg in [
            ("        float x[4*32]", "BEGIN_P;"),
            ("        " + projection, "SEG_P(ENC);"),
            ("        for (int j = 0; j < 4; ++j)", "SEG_P(PROJ);"),
            ("        mp_infer_gemm4_neon(n->W_actor", "SEG_P(REC);"),
            ("\n    }\n}\n", "SEG_P(HEAD);"),
        ]:
            h = replace(h, before, "        " + seg + "\n" + before)
        (out / "policy.h").write_text(h)
    fwd = "forward(&net," if new else "eval_policy_forward(net,"
    release = "close_scorer(&net);" if new else "eval_policy_close(net);"
    finish = "}\n#ifdef CHECK_BITS\n    check_free" if "check_free" in s else "}\n    " + release
    for before, seg in [
        ("const char* conf", "BEGIN_P;"),
        ("char err[1024]", "SEG_P(INIT);"),
        ("float obs[LANES", "SEG_P(LOAD);"),
        ("while (left) {", "SEG_P(RESET);"),
        (fwd + " obs, first, logits);", "pm.slots[PADDED]+=LANES;"),
        ("for (int i = 0; i < LANES; ++i) {\n            actions[i]", "SEG_P(FORWARD);"),
        ("step_slots(actions, obs);", "SEG_P(SAMPLE);"),
        ("const float* terminal = bref_terminals();", "SEG_P(ENV);"),
        (finish, "SEG_P(FINISH);"),
        ("bref_destroy();\n    return 0;", "SEG_P(RELEASE);"),
    ]:
        s = replace(s, before, seg + "\n    " + before)
    (out / "worker.c").write_text(s)
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-I" + str(src / "profile"),
            "-I" + str(out),
            "-I" + str(src),
            "-I" + str(xp / "reference"),
            "-I" + str(xp / "eval"),
            out / "worker.c",
            exe.parent / "frozen.o",
            xp / "build/breakout_ref_fma.o",
            out / "policy.o",
            xp / "build/eval_policy.o",
            xp / "build/eval_policy_puffer.o",
            "-lm",
            "-o",
            out / "probe-worker",
        ],
        check=True,
    )


def inspect_score(exe, base, seed, path, trace):
    trial = base / str(seed)
    tick = time.monotonic_ns
    start = tick()
    with tempfile.TemporaryDirectory(prefix="h2h-eval-"):
        cmd = [exe, "mpw:" + str(trial / "net.mpw"), str(7000000 + seed), "10", "--require-frozen"]
        t = tick()
        with subprocess.Popen(
            cmd,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if trace else None,
        ) as child:
            ready = tick()
            buf, err = child.communicate(timeout=1500)
            require(child.returncode == 0, "worker")
        got = tick()
        rows = [(i, 0, s, f, n, c) for i, s, f, n, c in RECORD.iter_unpack(buf)]
        parsed = tick()
        summary = evaluate.summarize(rows, 1024)
        stats = tick()
    clean = tick()
    body = evaluate.encode(rows)
    encoded = tick()
    compressed = gzip.compress(body, mtime=0)
    zipped = tick()
    path.write_bytes(compressed)
    written = tick()
    digest = evaluate.sha(path)
    done = tick()
    require(path.read_bytes() == (trial / "episodes.csv.gz").read_bytes(), "different episodes")
    r = dict(
        seed=seed,
        total=done - start,
        setup=t - start,
        native=got - t,
        popen=ready - t,
        parse_files=parsed - got,
        summarize=stats - parsed,
        unlink=clean - stats,
        encode=encoded - clean,
        gzip=zipped - encoded,
        write=written - zipped,
        sha=done - written,
        sha256=digest,
        decisions=summary["decisions"],
    )
    if trace:
        head, *lines = [list(map(int, l.split())) for l in err.decode().splitlines()]
        a, b, c, d = head
        workers = [dict(zip(["start", "stop", "groups", *SLOTS], row, strict=True)) for row in lines]
        assert t < a <= b <= c < d < got and len(workers) == 10
        assert sum(z["active"] for z in workers) == summary["decisions"]
        for z in workers:
            z["duration"] = z["stop"] - z["start"]
            z["start"] -= t
            z["stop"] -= t
        r.update(main=a - t, fork=b - t, fork_end=c - t, workers=workers)
    dump(path.with_suffix(".json"), r)
    return r


def collect(base, exe, out):
    for seed in range(265001, 265011):
        for kind in ["trace", "clean"] if seed % 2 else ["clean", "trace"]:
            trace = kind == "trace"
            inspect_score(
                out / "probe-worker" if trace else exe, base, seed, out / f"{seed}-{kind}.gz", trace
            )


def report(out):
    def rows(k):
        return [json.loads((out / f"{s}-{k}.json").read_text()) for s in range(265001, 265011)]

    pairs = list(zip(rows("clean"), rows("trace")))
    gap = median(max(0, t["main"] - t["popen"]) for c, t in pairs)
    results = []
    for c, t in pairs:
        wk = t["workers"]
        sums = lambda k: sum(w[k] for w in wk)
        d = {k: sums(k) for k in SLOTS[:16]}
        clocks = 7.53
        groups = sums("padded") / 4
        for k in ["enc", "proj", "rec", "head", "sample", "env", "finish"]:
            d[k] = max(0, d[k] - clocks * groups)
        d["forward"] -= 6 * clocks * groups
        d["forward_other"] = max(
            0, d.pop("forward") - sum(d[k] for k in ["enc", "proj", "rec", "head"])
        )
        d["sample"] -= 2 * clocks * sums("exp_n")
        d["exp"] = min(
            d["sample"], max(0, sums("exp_time") / sums("exp_n") - clocks) * sums("active")
        )
        d["sample"] -= d["exp"]
        start = c["popen"] + gap
        fork = min(w["start"] for w in wk) - t["main"]
        join = t["native"] - max(w["stop"] for w in wk)
        rest = c["native"] - start - fork - join
        require(rest > 0, "clock order")
        scale = rest / sum(d.values())
        d = {k: v * scale for k, v in d.items()}
        d.update(spawn=start, fork=fork, join=join)
        for k in "setup parse_files summarize unlink encode gzip write sha".split():
            d[k] = c[k]
        assert abs(sum(d.values()) - c["total"]) < 2
        rates = sorted(w["duration"] / max(1, w["active"]) for w in wk)
        results.append(
            dict(
                seed=t["seed"],
                timing=d,
                decisions=t["decisions"],
                padded=sums("padded"),
                ns_per_decision=c["native"] * 10 / c["decisions"],
                best_worker_ns=rates[0],
                worker_ns=rates,
            )
        )
    total = sum(c["total"] for c, t in pairs)
    for k in results[0]["timing"]:
        x = sum(r["timing"][k] for r in results)
        if x:
            print(f"{k:16s} {x / 1e7:8.3f} ms {100 * x / total:6.2f}%")
    print(
        "mean, median ms",
        total / 1e7,
        median(c["total"] for c, t in pairs) / 1e6,
        "trace median",
        median(t["total"] for c, t in pairs) / 1e6,
    )
    print(
        "median padded, live",
        median(r["padded"] for r in results),
        median(r["decisions"] for r in results),
    )
    print(
        "core ns (aggregate, best worker)",
        median(x["ns_per_decision"] for x in results),
        min(x["best_worker_ns"] for x in results),
    )
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--measure", type=Path)
    p.add_argument("--baseline", type=Path)
    opt = p.parse_args()
    if opt.build:
        compile_probe(opt.output.resolve(), opt.build.resolve())
    else:
        if opt.measure:
            collect(opt.baseline.resolve(), opt.measure.resolve(), opt.output.resolve())
        report(opt.output)
