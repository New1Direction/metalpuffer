"""Protect temporal ordering and carries across the two backward paths."""
from pathlib import Path
import tempfile

from isolation import identity, invoke

SEEDS = [782,17,33,1185277251]


def check(root, width, fp, envs, horizon, batches, groups, task, opt):
    at = 3*horizon*envs-3
    steps = 9*horizon*envs+7
    flags = ["--env","minigrid-"+task,"--learners",4,"--envs-per-learner",envs,
             "--arch","mingru","--hidden",width,"--layers",1,"--"+fp,"--horizon",horizon,
             "--minibatches",batches,"--epochs",3,"--steps-per-learner",steps,
             "--rollout-groups",groups,"--optimizer",opt,"--eval-episodes",19,
             "--obs","first-person"]

    def trial(name, more, seeds=SEEDS, mark=True):
        dst = root/name
        cmd = flags+["--seeds",",".join(map(str,seeds)),"--save-dir",dst]+more
        if mark:
            cmd += ["--eval-at",at]
        rows = invoke(cmd)
        assert rows[0]["fused_temporal"] == ("--no-temporal-fusion" not in more)
        if rows[0]["fused_temporal"]:
            assert not any(r.get("kernel")=="activation_backward" for r in rows)
        return identity(rows,seeds,dst)

    target = trial("control",["--no-temporal-fusion"])
    assert trial("fusion",[]) == target
    assert trial("reverse",[],SEEDS[::-1]) == target
    assert trial("solo",["--sequential"]) == target
    trial("partial",["--stop-at",at],mark=False)
    assert trial("resume",["--resume-dir",root/"partial","--no-temporal-fusion"],mark=False) == target
    print("PASS",width,fp,envs,horizon,batches,groups,task,opt,flush=True)


if __name__ == "__main__":
    for spec in [(16,"fp16",5,32,4,4,"dynamicobstacles","adamw"),
                 (16,"fp32",17,18,3,2,"memory","muon"),
                 (32,"fp16",16,64,1,2,"memory","adamw"),
                 (32,"fp32",27,16,4,3,"empty-5x5","adamw")]:
        with tempfile.TemporaryDirectory() as folder:
            check(Path(folder),*spec)
