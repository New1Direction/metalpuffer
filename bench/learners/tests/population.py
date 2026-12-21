"""Exercise mutable storage, order and stream isolation at the target size."""
from pathlib import Path
import hashlib
import json
import random
import struct
import tempfile

from isolation import invoke, identity


N, E, H = 512, 16, 16
SEEDS = list(range(2_970_001,2_970_001+N))
CUT = 253
STEPS = 899
# Mix two short partial rollouts with full rollouts. Keep momentum, clipping,
# repeated replay and a recurrent scan live at the point of interruption.
BASE = ["--env","minigrid-dynamicobstacles","--envs-per-learner",E,"--horizon",8,
        "--arch","mingru","--hidden",H,"--layers",1,"--fp16","--eval-episodes",4,
        "--obs","first-person","--encoder","compact","--steps-per-learner",STEPS,
        "--minibatches",2,"--epochs",3,"--learners",N]


def perturb(file):
    data = bytearray(file.read_bytes())
    size = struct.unpack_from("<I",data,52)[0]
    first_logit_bias = 64+64+80+4*(size-8)
    value = struct.unpack_from("<f",data,first_logit_bias)[0]
    struct.pack_into("<f",data,first_logit_bias,value+1)
    struct.pack_into("<Q",data,56,0)
    stamp = 14695981039346656037
    for byte in data:
        stamp = (stamp^byte)*1099511628211%(2**64)
    struct.pack_into("<Q",data,56,stamp)
    file.write_bytes(data)


def increments(folder):
    streams = set()
    for seed in SEEDS:
        p = (folder/f"seed-{seed}.ckpt").read_bytes()
        size = struct.unpack_from("<I",p,52)[0]
        first = 64+64+80+12*size
        stride,left = divmod(len(p)-first-E*(8+H*4),E)
        assert left==0 and stride>=2*625+40
        for e in range(E):
            i = first+e*stride
            lo,hi = struct.unpack_from("<QQ",p,i+16)
            assert lo&1
            streams.add((lo,hi))
        draws = [struct.unpack_from("<II",p,first+E*stride+e*8)[1] for e in range(E)]
        assert sum(draws)==CUT
    assert len(streams)==N*E
    return len(streams)


def execute(work):
    def train(seeds,destination,*more):
        records = invoke([*BASE,"--seeds",",".join(map(str,seeds)),"--save-dir",destination,*more])
        initial = [r["weight_digest"] for r in records if r["type"]=="initial"]
        assert len(set(initial))==len(initial)==N
        last = [r for r in records if r["type"]=="policy"][-N:]
        assert [r["seed"] for r in last]==seeds
        assert sum(r["updates"] for r in last)==records[-1]["lifetime_optimizer_updates"]
        return identity(records,seeds,destination)

    def trial(seeds,*flags):
        with tempfile.TemporaryDirectory(dir=work) as folder:
            return train(seeds,Path(folder)/"result",*flags)

    marks = ["--eval-at",CUT]
    golden = trial(SEEDS,*marks)
    other = SEEDS.copy()
    random.Random(7243).shuffle(other)
    assert golden==trial(other,*marks)
    other = SEEDS.copy()
    changed = other[267]
    other[267] = 2_985_555
    fresh = trial(other,*marks)
    assert all(golden[i]==fresh[i] for i in set(SEEDS)&set(other))
    assert golden[changed]["weights"]!=fresh[other[267]]["weights"]

    cut = work/"cut"
    train(SEEDS,cut,"--stop-at",CUT)
    count = increments(cut)
    resume = ["--resume-dir",cut]
    assert golden==trial(SEEDS,*resume)
    touched = SEEDS[399]
    perturb(cut/f"seed-{touched}.ckpt")
    modified = trial(SEEDS,*resume)
    assert [s for s in SEEDS if golden[s]!=modified[s]]==[touched]
    assert golden[touched]["weights"]!=modified[touched]["weights"]
    signature = hashlib.sha256(json.dumps(golden,sort_keys=True).encode()).hexdigest()
    print(json.dumps(dict(learners=N,environments=E*N,streams=count,snapshot_sha256=signature,
                          exact_resume=N,permuted=N,unchanged_after_seed=N-1,changed_seed=changed,
                          unchanged_after_bias=N-1,changed_bias=touched),sort_keys=True))


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        execute(Path(folder))
