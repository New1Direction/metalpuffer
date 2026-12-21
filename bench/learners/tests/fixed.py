"""Make the fixed-input inference control consume the actual reset features."""
from pathlib import Path
import tempfile

from isolation import invoke


def records(folder,name,n,shape):
    raw = (folder/(name+".bin")).read_bytes()
    assert len(raw)==n*shape
    return [raw[i*shape:(i+1)*shape] for i in range(n)]


def compare(work,task,extra,precision):
    n,e,t = 3,17,3
    rows = ((e+15)//16)*16
    flags = ["--env","minigrid-"+task,"--seed",2_996_001,"--learners",n,
             "--envs-per-learner",e,"--steps-per-learner",e*t,"--horizon",t,
             "--hidden",16,"--layers",1,"--epochs",1,"--eval-episodes",0,
             "--no-pose-cache","--"+precision,*extra]
    train = invoke([*flags,"--dump",work/"train"])
    probe = invoke([*flags,"--mode","inference","--dump",work/"probe"])
    assert probe[-1]["samples"]==train[-1]["training_decisions"]==n*e*t
    assert probe[-1]["environment_decisions"]==probe[-1]["optimizer_updates"]==0
    for name,unit in (("x",train[0]["inputs"]*(2 if precision=="fp16" else 4)),("heads",8*4)):
        size = train[0]["memory"][name]//n
        assert size==probe[0]["memory"][name]//n
        a,b = (records(work/folder,name,n,size) for folder in ("train","probe"))
        for l in range(n):
            assert a[l][:e*unit]==b[l][:e*unit],(task,precision,name,l)
            if name=="x":
                assert not any(b[l][e*unit:rows*unit]),"nonzero padded inputs"


if __name__=="__main__":
    for task,extra in (
        ("keycorridor",["--encoder","objects","--item-memory"]),
        ("memory",["--arch","mingru","--history"]),
        ("obstructedmaze",["--encoder","objects","--item-memory","--history"]),
        ("dynamicobstacles",["--obs","first-person","--encoder","compact"]),
    ):
        for precision in ("fp16","fp32"):
            with tempfile.TemporaryDirectory() as tmp:
                compare(Path(tmp),task,extra,precision)
    print("PASS 408 reset inputs and first policy heads in fixed-input inference")
