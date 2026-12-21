#!/usr/bin/env python3
"""Specific legal trajectories, terminal observations and RGB byte checks."""
from collections import deque
import argparse
import ctypes as C
import json
import os

import numpy as np
from differential import HERE, ROOT, setup, sample, check, RESET

lib = C.CDLL(str(HERE/"pixels.dylib"))
lib.frame.argtypes = [C.c_char_p, C.c_int, C.c_uint64, C.c_void_p, C.c_int,
                      C.c_int, C.c_int, C.c_void_p]
DELTA = [(1,0), (0,1), (-1,0), (0,-1)]


def compare(env, i, seed, actions, cpu_only):
    tape = np.array([[RESET, *actions]], dtype=np.uint8)
    ref, decisions = sample(env, i, seed, tape, len(actions)+1)
    assert decisions == len(actions) and (tape == RESET).sum() == 1, (i, actions)
    check(tape, i, seed, ref, cpu_only)
    for pov in [False, True]:
        expected = env.get_frame(tile_size=8, agent_pov=pov)
        for gpu in range(1 if cpu_only else 2):
            actual = np.zeros_like(expected)
            assert not lib.frame(os.fsencode(ROOT), i, seed, tape.ctypes.data+1,
                                 len(actions), pov, gpu, actual.ctypes.data)
            if not np.array_equal(expected, actual):
                ix = tuple(np.argwhere(expected != actual)[0])
                raise AssertionError(dict(task=i, seed=seed, pov=pov, gpu=gpu,
                                          index=ix, expected=expected[ix], actual=actual[ix],
                                          channels=int(np.sum(expected != actual))))
    return ref[-1]


def face(env, target):
    """Test fixture only. Navigate the upstream board to a specific interaction."""
    visited = set()
    q = deque([((*env.agent_pos, env.agent_dir), [])])
    while q:
        (x, y, d), actions = q.popleft()
        if (x, y, d) in visited:
            continue
        visited.add((x, y, d))
        u, v = x+DELTA[d][0], y+DELTA[d][1]
        if (u, v) == target:
            return actions
        q.append(((x,y,(d+1)%4),actions+[1]))
        q.append(((x,y,(d-1)%4),actions+[0]))
        o = env.grid.get(u,v)
        if o is None or (o.type == "door" and o.is_open):
            q.append(((u,v,d),actions+[2]))
    raise ValueError(target)


def fixtures():
    # An explicit trivial route tests all combinations of time and termination.
    finish = [2, 2, 1, 2, 2]
    yield 0, "terminal", finish, (1,0,2)
    yield 0, "truncate", [6]*100, (0,1,1)
    yield 0, "last-move", [6]*95+finish, (1,1,2)
    yield 8, "walk-into-wall", [0,2], (1,0,0)
    yield 7, "lava", [2,2,2], (1,0,1)
    yield 10, "wrong-cue", [3,2,0,2], (1,0,1)
    yield 10, "matching-cue", [2,1,2], (1,0,2)
    yield 9, "multiroom-door", [0,5,2,2], (1,0,2)
    # Each waypoint is a cell to face and a sequence to execute there.
    yield 3, "locked-without-key", [((5,2),[5,2])], (0,0,1)
    yield 3, "pick-unlock-reclose", [((1,6),[3]),((5,2),[5,5,5])], (0,0,1)
    yield 3, "doorkey-solve", [((1,6),[3]),((5,2),[5]),((6,6),[2])], (1,0,2)
    yield 11, "unlock", [((1,1),[3]),((5,4),[5])], (1,0,2)
    yield 14, "blue-first", [((11,5),[5])], (1,0,1)
    yield 14, "red-then-blue", [((4,2),[5]),((11,5),[5])], (1,0,2)
    yield 15, "box-inventory", [((4,1),[3])], (0,0,1)
    yield 15, "box-reveal", [((4,1),[5,3])], (0,0,1)
    yield 15, "obstructed", [((4,4),[3]),((1,4),[4]),((4,1),[5,3]),
                              ((5,4),[5]),((1,1),[4]),((7,4),[3])], (1,0,2)
    yield 5, "corridor", [((2,3),[5]),((1,4),[5]),((1,5),[3]),((4,5),[5]),
                           ((3,4),[4]),((5,5),[3])], (1,0,2)
    yield 12, "fetch", [((2,6),[3])], (1,0,2)
    yield 13, "pick-wrong-box", [((1,1),[3])], (1,0,1)
    yield 13, "put-near", [((3,2),[3]),((2,1),[4])], (1,0,2)
    yield 13, "occupied-drop", [((3,2),[3]),((1,1),[4])], (1,0,1)
    yield 12, "wrong-fetch", [((6,1),[3])], (1,0,1)
    yield 13, "destroy-box", [((1,1),[5])], (0,0,1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--from-case", help="skip completed cases when diagnosing fixtures")
    args = p.parse_args()
    with open(args.out,"x") as f:
        for i in range(0 if args.from_case else 16):
            name, env = setup(i)
            for seed in [0, 55, 2**32-1, 2**61+791]:
                for rotation in range(4):
                    compare(env, i, seed, [1]*rotation, args.cpu_only)
            print(json.dumps(dict(task=i, env=name, rgb_frames=32)), file=f, flush=True)
            env.close()
        for i, label, sequence, wanted in fixtures():
            if args.from_case and args.from_case != label:
                continue
            args.from_case = None
            _, env = setup(i)
            env.reset(seed=55)
            actions = []
            if isinstance(sequence[0],tuple):
                for cell, commands in sequence:
                    part = face(env, cell)+commands
                    for a in part:
                        env.step(a)
                    actions.extend(part)
            else:
                actions = sequence
            row = compare(env, i, 55, actions, args.cpu_only)
            result = tuple(int(x) for x in row[5:8])
            assert result == wanted, (label, result, wanted, actions)
            print(label, len(actions), "PASS")
            print(json.dumps(dict(task=i, case=label, seed=55, actions=actions, result=result,
                                  rgb_frames=2)), file=f, flush=True)
            env.close()


if __name__ == "__main__":
    main()
