"""The finite-state optimization must be invisible to every policy."""
import tempfile
from pathlib import Path

from isolation import invoke, identity

SEEDS = [874,23,69123,0xF00014]


def test(task, width, layers, precision, epochs, batches, envs, horizon, root):
    base = ["--env","minigrid-"+task,"--envs-per-learner",envs,"--hidden",width,
            "--horizon",horizon,"--epochs",epochs,"--minibatches",batches,
            "--layers",layers,"--"+precision,"--steps-per-learner",6*envs*horizon+1,
            "--learners",4,"--eval-episodes",13]
    boundary = 2*envs*horizon+3

    def sample(name, extra, expect=True, seeds=SEEDS, marks=True):
        folder = root/name
        flags = base+["--seeds",",".join(map(str,seeds)),"--save-dir",folder,*extra]
        if marks:
            flags += ["--eval-at",boundary]
        rows = invoke(flags)
        assert rows[0]["project_poses"] == expect
        if "--rollout-groups" in extra:
            assert rows[0]["groups"] == extra[extra.index("--rollout-groups")+1]
        assert rows[-1]["gradient_samples"] == rows[-1]["training_decisions"]*epochs
        summary = rows[-1]
        prior = next(r["prior_updates"] for r in rows if r["type"] == "ready")
        assert summary["lifetime_optimizer_updates"] == summary["optimizer_updates"]+prior
        if expect:
            assert rows[-1]["projected_rows"] == rows[0]["pose_rows"]*rows[-1]["optimizer_updates"]
        else:
            assert rows[-1]["projected_rows"] == 0
        return identity(rows,seeds,folder)

    expected = sample("direct",["--no-pose-cache"],False)
    assert sample("features",["--no-projection"],False) == expected
    assert sample("projection",[]) == expected
    # One SIMD group must still write the predictions for both halves of each pose table tile.
    assert sample("single-group",["--rollout-groups",1]) == expected
    assert sample("sequential",["--sequential"]) == expected
    assert sample("reverse",[],seeds=SEEDS[::-1]) == expected
    sample("first",["--stop-at",boundary],marks=False)
    assert sample("resume",["--resume-dir",root/"first"],marks=False) == expected
    assert sample("resume-direct",["--resume-dir",root/"first","--no-pose-cache"],False,marks=False) == expected
    print("PASS",task,width,layers,precision,epochs,batches,envs,horizon,flush=True)


if __name__ == "__main__":
    for case in [("empty-5x5",16,1,"fp16",3,4,17,32),
                 ("empty-8x8",16,1,"fp16",1,1,16,64),
                 ("empty-8x8",48,3,"fp32",2,2,13,32),
                 ("empty-16x16",64,2,"fp16",3,1,16,64)]:
        with tempfile.TemporaryDirectory() as folder:
            test(*case,Path(folder))
