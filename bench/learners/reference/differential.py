#!/usr/bin/env python3
"""Drive the unmodified Farama CPU implementation and both native backends.

255 is a reset event, 254 marks padding. Neither counts as a decision.
"""
import argparse
import ctypes as C
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium as gym
import minigrid
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIB = C.CDLL(str(HERE/"replay.dylib"))
LIB.run.argtypes = [C.c_int, C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_uint64,
                    C.c_void_p, C.c_void_p]
if "MiniGrid-Empty-5x5-v0" not in gym.registry:
    minigrid.register_minigrid_envs()
RESET, PAD = 255, 254
PREFIX = ["error", "x", "y", "direction", "step", "terminated", "truncated", "result",
          "inventory", "target", "other", "syntax", "p", "q", "ball0", "ball1",
          "ball2", "ball3", "reward-low", "reward-high"]


def setup(i):
    spec = (C.c_int*6)()
    label = C.c_char_p()
    if not LIB.spec(i, spec, C.byref(label)):
        raise ValueError(i)
    name = "MiniGrid-" + label.value.decode() + "-v0"
    env = gym.make(name).unwrapped
    ref = [i, env.width, env.height, env.max_steps, env.action_space.n,
           int(env.see_through_walls)]
    if list(spec) != ref or env.agent_view_size != 7:
        raise AssertionError([name, list(spec), ref])
    return name, env


def token(obj):
    if obj is None:
        return 0
    k, c, s = obj.encode()
    hidden = obj.contains if k == 7 else None
    return k | c << 4 | s << 7 | ((COLOR_TO_IDX[hidden.color]+1) << 9 if hidden else 0)


def mission(env, i):
    def pos(xy):
        return int(xy[0]+env.width*xy[1])
    a = b = syntax = p = q = 0
    if i in (5, 15):
        a = token(env.obj)
    if i == 10:
        p, q = pos(env.success_pos), pos(env.failure_pos)
    if i == 11:
        p = pos(env.door.cur_pos)
    if i == 12:
        a = OBJECT_TO_IDX[env.targetType] | COLOR_TO_IDX[env.targetColor] << 4
        syntax = ["get a", "go get a", "fetch a", "go fetch a", "you must fetch a"].index(
            env.mission.rsplit(" ", 2)[0])
    if i == 13:
        a = OBJECT_TO_IDX[env.move_type] | COLOR_TO_IDX[env.moveColor] << 4
        b = OBJECT_TO_IDX[env.target_type] | COLOR_TO_IDX[env.target_color] << 4
        p = pos(env.target_pos)
    if i == 14:
        p, q = map(env.grid.grid.index, (env.red_door, env.blue_door))
    if i == 15:
        p = next(j for j, o in enumerate(env.grid.grid) if o and o.type == "door")
    return a, b, syntax, p, q


def stream(env):
    data = env.np_random.bit_generator.state
    rng = data["state"]
    buf = rng["state"].to_bytes(16, "little") + rng["inc"].to_bytes(16, "little")
    pending = data["has_uint32"]
    return np.frombuffer(buf+pending.to_bytes(2,"little")+
                         (pending*data["uinteger"]).to_bytes(4, "little"), "<u2")


def sample(env, task, base, tape, remaining):
    """Populate expected rows from Gym without importing any native game code."""
    n = tape.size
    w, h = env.width, env.height
    out = np.zeros((n, 88+w*h), np.uint16)
    images = np.zeros((n,7,7,3), np.uint8)
    rewards = np.zeros(n, np.float32)
    decisions = 0
    reset = True
    for j, action in enumerate(tape.flat):
        if decisions >= remaining:
            tape.flat[j:] = PAD
            break
        if j % tape.shape[1] == 0 or reset:
            tape.flat[j] = RESET
            obs = env.reset(seed=base+j)[0]
            reward = 0
            term = trunc = reset = False
            context = mission(env, task)
            rng = stream(env)
        else:
            obs, reward, term, trunc, _ = env.step(int(action))
            decisions += 1
            reset = term or trunc
            if task == 8:
                rng = stream(env)
        row = out[j]
        row[1:14] = (*env.agent_pos, obs["direction"], env.step_count,
                     term, trunc, 2 if reward > 0 else 0 if reward < 0 else 1,
                     token(env.carrying), *context)
        if task == 8:
            row[14:18] = [o.cur_pos[0]+o.cur_pos[1]*w for o in env.obstacles]
        row[20:39] = rng
        images[j] = obs["image"]
        rewards[j] = reward
        row[88:] = [token(o) if o else 1 for o in env.grid.grid]
    out[:,18:20] = rewards.view(np.uint16).reshape(-1,2)
    img = images.transpose(0,2,1,3).reshape(n,49,3).astype(np.uint16)
    out[:,39:88] = img[:,:,0] | img[:,:,1] << 4 | img[:,:,2] << 7
    return out, decisions


def check(tape, task, base, ref, cpu_only):
    for gpu in range(1 if cpu_only else 2):
        out = np.zeros_like(ref)
        rc = LIB.run(gpu, os.fsencode(ROOT), task, *tape.shape, base,
                     tape.ctypes.data, out.ctypes.data)
        if rc:
            raise RuntimeError(f"replay error {rc}")
        if not np.array_equal(ref, out):
            j, k = map(int, np.argwhere(ref != out)[0])
            field = (PREFIX[k] if k < 20 else f"rng[{k-20}]" if k < 39
                     else f"view[{k-39}]" if k < 88 else f"grid[{k-88}]")
            start = int(np.where(tape.ravel()[:j+1] == RESET)[0][-1])
            raise AssertionError(dict(backend=["cpu", "metal"][gpu], event=j, field=field,
                                      seed=base+start, actions=tape.ravel()[start+1:j+1].tolist(),
                                      expected=int(ref[j,k]), actual=int(out[j,k])))


def run(job):
    task, args = job
    report = dict(task=task, transitions=0, resets=0, successes=0, terminations=0,
                  truncations=0, collisions=0, action_seed=args.seed+task,
                  metal=not args.cpu_only, passed=False)
    t = time.monotonic()
    h = hashlib.sha256()
    try:
        name, env = setup(task)
        report["env"] = name
        random = np.random.default_rng(args.seed+task)
        count = 0
        while report["transitions"] < args.transitions:
            # Exercise high and low halves of SeedSequence. Use lanes long
            # enough to see natural timeouts at every registered limit.
            base = args.seed + task*10_000_000 + count*32768 + ((count % 2) << 51)
            tape = random.integers(0, env.action_space.n, (16, 2048), dtype=np.uint8)
            ref, n = sample(env, task, base, tape, args.transitions-report["transitions"])
            check(tape, task, base, ref, args.cpu_only)
            live = tape.ravel() != PAD
            report["transitions"] += n
            report["resets"] += int((tape == RESET).sum())
            report["successes"] += int((ref[:,7] == 2).sum())
            report["collisions"] += int(((ref[:,7] == 0) & live).sum())
            report["terminations"] += int(ref[:,5].sum())
            report["truncations"] += int(ref[:,6].sum())
            h.update(tape.tobytes())
            h.update(ref.tobytes())
            count += 1
        report.update(passed=True, trace_sha256=h.hexdigest())
        env.close()
    except Exception:
        report["error"] = traceback.format_exc()
    report["seconds"] = round(time.monotonic()-t, 3)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(16)))
    parser.add_argument("--transitions", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=91001)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.transitions < 1:
        parser.error("need positive transition count")
    ok = True
    with args.out.open("x") as f, multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        for result in pool.imap_unordered(run, [(i,args) for i in args.tasks]):
            print(json.dumps(result,sort_keys=True),file=f,flush=True)
            print(result["task"],result.get("env"),result["transitions"],
                  "PASS" if result["passed"] else result["error"][-500:],flush=True)
            ok &= result["passed"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
