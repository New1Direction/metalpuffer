#!/usr/bin/env python3
"""Change one learner at a time, then compare every other byte by seed."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SEEDS = [67,0x80000043,113,775]
ARGS = ["--env","minigrid-dynamicobstacles","--envs-per-learner",17,
        "--steps-per-learner",1537,"--horizon",16,"--minibatches",4,"--epochs",2,
        "--arch","mingru","--hidden",32,"--layers",2,"--fp16","--eval-episodes",9,
        "--obs","first-person","--encoder","compact"]


def invoke(args, expect=0):
    cmd = ["./metalpuffer", *map(str,args), "--jsonl","-"]
    proc = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=90)
    if proc.returncode != expect:
        raise AssertionError((cmd,proc.returncode,proc.stderr))
    if expect:
        return proc.stderr
    rows = [json.loads(s) for s in proc.stdout.splitlines()]
    assert rows[-1]["faults"] == 0
    return rows


def identity(rows, seeds, directory):
    snapshots = [r for r in rows if r["type"]=="policy"]
    result = {}
    for seed in seeds:
        row = [r for r in snapshots if r["seed"]==seed][-1]
        checkpoint = (directory/f"seed-{seed}.ckpt").read_bytes()
        result[seed] = dict(checkpoint_sha256=hashlib.sha256(checkpoint).hexdigest(),
                            weights=row["weight_digest"],eval=row["eval_digest"])
    assert len({r["weights"] for r in result.values()}) == len(seeds)
    return result


def test(root):
    def run(label,extra=(),seeds=SEEDS):
        dest = root/label
        flags = [*ARGS,"--learners",len(seeds),"--seeds",",".join(map(str,seeds)),
                 "--save-dir",dest,*extra]
        rows = invoke(flags)
        return identity(rows,seeds,dest)
    marks = ["--eval-at",717]
    golden = run("full",marks)
    assert golden == run("sequential",marks+["--sequential"])
    assert golden == run("reverse",marks,SEEDS[::-1])
    other = SEEDS.copy()
    other[1] = 513
    changed = run("seed-change",marks,other)
    assert changed[513] != golden[SEEDS[1]]
    for seed in SEEDS:
        if seed != SEEDS[1]:
            assert golden[seed] == changed[seed]
    for seed in SEEDS:
        assert golden[seed] == run(f"solo{seed}",marks,[seed])[seed]
    cut = run("cut",["--stop-at",717])
    continuation = ["--resume-dir",root/"cut"]
    assert golden == run("resume",continuation)
    evaluated = invoke([*ARGS,"--seed",SEEDS[0],"--mode","eval",*continuation])
    row = next(r for r in evaluated if r["type"] == "policy")
    assert row["eval_digest"] == cut[SEEDS[0]]["eval"]

    # Damage one FP32 weight and require detection. Then make the same
    # perturbation part of a valid fixture and verify update isolation.
    filename = root/"cut"/f"seed-{SEEDS[0]}.ckpt"
    data = bytearray(filename.read_bytes())
    offset = 64+64+80  # Snapshot, Hyper, Stats
    struct.pack_into("<f",data,offset,struct.unpack_from("<f",data,offset)[0]+.75)
    filename.write_bytes(data)
    err = invoke([*ARGS,"--seed",SEEDS[0],*continuation],2)
    assert "checksum" in err
    struct.pack_into("<Q",data,56,0)
    check = 14695981039346656037
    for value in data:
        check = ((check^value)*1099511628211) & ((1<<64)-1)
    struct.pack_into("<Q",data,56,check)
    filename.write_bytes(data)
    perturb = run("perturb",continuation)
    assert perturb[SEEDS[0]]["weights"] != golden[SEEDS[0]]["weights"]
    for seed in SEEDS[1:]:
        assert perturb[seed] == golden[seed]

    # Every environment must have a distinct PCG increment on reset.
    prefix = offset+3*struct.unpack_from("<i",data,52)[0]*4
    streams = set()
    for seed in SEEDS:
        raw = (root/"full"/f"seed-{seed}.ckpt").read_bytes()
        stride = (len(raw)-prefix)//32 - 8 - 2*32*4
        assert stride >= 2*625+40
        for e in range(17):
            start = prefix+e*stride
            streams.add(raw[start+16:start+32])
    assert len(streams) == 17*len(SEEDS)
    assert "Duplicate" in invoke([*ARGS,"--learners",2,"--seeds","2,2"],2)
    assert "working-set" in invoke([*ARGS,"--learners",4096,"--horizon",512],2)
    assert "Invalid" in invoke([*ARGS,"--lr","nan"],2)
    assert "Unknown" in invoke([*ARGS,"--num-policies",3],2)
    for obs in ("rgb","rgb-first-person"):
        row = invoke([*ARGS,"--obs",obs,"--steps-per-learner",37,"--eval-episodes",1])[-1]
        assert row["training_decisions"] == 37
    # Mixed hyperparameters and optimizers in the same shape group.
    hp = root/"hyper.csv"
    lines = [f"{seed},{'muon' if i%2 else 'adamw'},{i%2},1,0.00{i+1},.02,.1,.96,.92,.5,.7,.01,.8,.98,.001,.93"
             for i,seed in enumerate(SEEDS)]
    hp.write_text("\n".join(lines))
    mixed = root/"mixed"
    rows = invoke([*ARGS,"--learners",len(SEEDS),"--hyper-file",hp,"--save-dir",mixed])
    reference = identity(rows,SEEDS,mixed)
    for seed, line in zip(SEEDS,lines):
        hp.write_text(line)
        directory = root/f"mixed{seed}"
        rows = invoke([*ARGS,"--hyper-file",hp,"--save-dir",directory])
        assert reference[seed] == identity(rows,[seed],directory)[seed]
    print(json.dumps(dict(passed=True,seeds=SEEDS,streams=len(streams),snapshots=golden,
                          influenced_by_perturbation=[SEEDS[0]],mixed=reference),sort_keys=True))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))
