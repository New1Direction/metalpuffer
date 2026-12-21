"""Action priors can only modify the initial trainable logit biases."""
import tempfile
from pathlib import Path

import numpy as np
from isolation import invoke


def evaluate(folder, *extra):
    rows = invoke(["--env","minigrid-memory","--obs","first-person","--history",
                   "--arch","mingru","--layers",1,"--hidden",16,"--fp16",
                   "--learners",4,"--eval-episodes",24,"--mode","eval","--dump",folder,
                   *extra])
    w = np.fromfile(folder/"weights.bin","<f4").reshape(4,-1)
    scores = [r["eval_digest"] for r in rows if r["type"]=="policy"]
    return w,scores


def main(root):
    flags = ["--action-bias","0,0,1.5,-4,-4,-4,-4"]
    base,uniform = evaluate(root/"base","--random-policy")
    biased,control = evaluate(root/"biased",*flags,"--random-policy")
    assert control == uniform
    np.testing.assert_array_equal(base[:,:-8],biased[:,:-8])
    assert (base[:,-8:]==0).all()
    assert (biased[:,-8:]==[0,0,1.5,-4,-4,-4,-4,0]).all()
    assert "one initial bias" in invoke(["--env","minigrid-dynamicobstacles",*flags],2)
    assert "bias" in invoke(["--env","minigrid-empty-8x8","--action-bias","0,0,0,0,0,0,-7"],2)
    assert "Invalid" in invoke(["--env","minigrid-empty-8x8","--action-bias","nan"],2)
    print("PASS action biases, uniform-policy invariance and invalid arguments")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as name:
        main(Path(name))
