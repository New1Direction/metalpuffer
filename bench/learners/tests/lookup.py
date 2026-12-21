"""Every reachable pose vs Farama, then policy bytes with lookup disabled."""
from pathlib import Path
import tempfile
import numpy as np

from camera import reference, setup
from campaign import settings
from isolation import invoke
from kernel_lab import fingerprint


def check(task, encoder, directory):
    args = settings(task,76031,5,1027)
    args += ["--encoder",encoder,"--hidden",16,"--layers",1,"--horizon",8,
             "--envs-per-learner",5,"--eval-episodes",12,"--arch","mingru"]
    if encoder == "objects":
        args += ["--fp32"]
    fast = invoke([*args,"--dump",directory])
    slow = invoke([*args,"--no-pose-cache"])
    assert fast[0]["pose_cache"] and not slow[0]["pose_cache"]
    assert fingerprint(fast) == fingerprint(slow)
    _,env = setup(task)
    obs = env.reset(seed=9)[0]
    dtype = np.float16 if fast[0]["fp16"] else np.float32
    d = fast[0]["inputs"]
    table = np.fromfile(directory/"poses.bin",dtype).reshape(-1,4,d)
    checked = 0
    for x in range(1,env.width-1):
        for y in range(1,env.height-1):
            for direction in range(4):
                env.agent_pos = (x,y)
                obs["direction"] = env.agent_dir = direction
                want = reference(env,obs,(0,0,0),"full",encoder,d)
                assert np.array_equal(table[(y-1)*(env.width-2)+x-1,direction],want.astype(dtype)), (task,x,y,direction)
                checked += 1
    env.close()
    return checked


if __name__ == "__main__":
    poses = 0
    for task in range(3):
        for encoder in ("relative","objects"):
            with tempfile.TemporaryDirectory() as tmp:
                poses += check(task,encoder,Path(tmp)/"dump")
    print(f"PASS {poses} pose entries and 30 recurrent policies")
