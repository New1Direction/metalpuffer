"""Print a native command for one arm of a registered 512-learner study."""
import argparse
import hashlib
import json
import shlex
import sys

from quality import FILE, N, TASKS, trials


def cohort(task, block=None):
    """Rebuild commands from the locked definitions, never from recorded shell text."""
    conf = FILE.read_bytes()
    if hashlib.sha256(conf).hexdigest() != "45494c966dee9248c5b85097907136be60d6afc01832303fe4b0b951421b0f95":
        raise ValueError("Recipe checksum differs from the confirmation lock")
    i = TASKS.index(task)
    if block is None:
        yield from trials(json.loads(conf), i, "confirm")
        return

    original = sys.path.copy()
    sys.path.insert(0, str(FILE.parents[1] / "finish30"))
    try:
        from rounds import BLOCKS, commands, tasks
    finally:
        sys.path[:] = original
    if block not in BLOCKS or i not in tasks("both"):
        names = ", ".join(TASKS[j] for j in tasks("both"))
        raise ValueError(f"Choose a block from 0 to 9 for one of {names}")
    for role, arm, _, args in commands(i, block, "both"):
        if role != "fixed":
            yield arm, args


def render(args):
    return shlex.join(["./metalpuffer", *map(str, args), "--jsonl", "-"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--arm", choices=("population","initial","uniform","single"), default="population")
    p.add_argument("--index", type=int, help="Zero-based index for a standalone run")
    p.add_argument("--finish30-block", type=int, choices=range(10),
                   help="Print the candidate from the separate four-task timing study")
    a = p.parse_args()
    if (a.index is not None) != (a.arm == "single"):
        p.error("Set --index only and always for --arm single")
    if a.index is not None and not 0 <= a.index < N:
        p.error(f"Index must be in 0..{N-1}")
    if a.arm == "single" and a.finish30_block not in (None, 0):
        p.error("The timing study included standalone controls only for block 0")
    try:
        matching = [args for arm, args in cohort(a.task, a.finish30_block) if arm == a.arm]
    except ValueError as e:
        p.error(str(e))
    matching.sort(key=lambda args: int(args[args.index("--seed")+1]))
    print(render(matching[a.index or 0]))


if __name__ == "__main__":
    main()
