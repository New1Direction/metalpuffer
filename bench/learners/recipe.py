"""Print an exact native command for one arm of the locked quality study."""
import argparse
import hashlib
import json
import shlex
import sys

from quality import FILE, N, TASKS, trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--arm", choices=("population","initial","uniform","single"),default="population")
    p.add_argument("--index",type=int,help="Zero-based index for a standalone run")
    a = p.parse_args()
    if (a.index is not None) != (a.arm=="single"):
        p.error("Set --index only and always for --arm single")
    if a.index is not None and not 0<=a.index<N:
        p.error(f"Index must be in 0..{N-1}")
    conf = FILE.read_bytes()
    if hashlib.sha256(conf).hexdigest()!="45494c966dee9248c5b85097907136be60d6afc01832303fe4b0b951421b0f95":
        sys.exit("Recipe checksum differs from the confirmation lock")
    cohort = list(trials(json.loads(conf),TASKS.index(a.task),"confirm"))
    matching = [args for arm,args in cohort if arm==a.arm]
    matching.sort(key=lambda args: args[args.index("--seed")+1])
    flags = matching[a.index or 0]
    print(shlex.join(["./metalpuffer",*map(str,flags),"--jsonl","-"]))


if __name__=="__main__":
    main()
