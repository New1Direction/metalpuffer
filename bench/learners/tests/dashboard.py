"""Ensure replay, AppKit and extra synchronization leave policies untouched."""
import argparse
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from campaign import emit, metadata, output, run, settings
from develop import SCREEN, trial
from isolation import invoke
from kernel_lab import fingerprint


def check(tmp):
    for task in (8,10):
        args = settings(task,203040,8,1827)
        args += ["--epochs",2,"--layers",1,"--hidden",16,"--envs-per-learner",17,
                 "--horizon",16,"--minibatches",4,"--eval-episodes",3]
        png = tmp/f"{task}.png"
        plain = invoke(args)
        viewed = invoke([*args,"--dashboard-snapshot",png,"--dashboard-learner",7])
        assert fingerprint(plain) == fingerprint(viewed)
        panel = next(r for r in viewed if r["type"]=="dashboard")
        assert panel["selected"] == 7 and panel["replay_checks"] == 8
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 5000
    assert "dashboard" in invoke([*args,"--dashboard-learner",8,"--dashboard"],2)
    print("PASS dashboard replay for MinGRU, dynamic objects and partial batches")


def measurement(args, tmp):
    times = {0:[],1:[]}
    with output(args.live) as f:
        emit(f,metadata())
        for i in range(args.pairs):
            seed = 1720000+i*1000
            cohort = settings(3,seed,512,args.steps)
            hp = tmp/"dashboard.csv"
            grid = SCREEN[:12]
            hp.write_text("\n".join(trial(seed+j,grid[j%len(grid)]) for j in range(512)))
            cohort += ["--encoder","objects","--zero-value-head","--hidden",32,"--layers",1,
                       "--epochs",1,"--hyper-file",hp]
            checks = []
            for live in (i%2,1-i%2):
                flags = list(cohort)
                if live:
                    flags += ["--dashboard","--dashboard-learner",5]
                r = run(f,f"dash-{i}-{live}",flags,extra=dict(live=live,seed=seed,grid=grid,pair=i))
                if not r["ok"]:
                    continue
                rows = r["rows"]
                checks.append(fingerprint(rows))
                times[live].append((r["process_s"],rows[-1]["train_s"]))
                if live:
                    panel = next(j for j in rows if j["type"] == "dashboard")
                    assert panel["frames"] > 0 and panel["replay_checks"] == 512
            emit(f,dict(event="comparison",pair=i,checks=checks))
            assert len(checks) == 2 and checks[0] == checks[1]
        emit(f,metadata())
        for k in (0,1):
            print("process_s" if k == 0 else "train_s",
                  [statistics.median(v[k] for v in group) for group in times.values()],
                  "median paired overhead",statistics.median(b[k]/a[k]-1 for a,b in zip(*times.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live",help="output JSONL for real window runs")
    p.add_argument("--pairs",type=int,default=6)
    p.add_argument("--steps",type=int,default=250_000)
    opts = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        if opts.live:
            measurement(opts,Path(folder))
        else:
            check(Path(folder))
