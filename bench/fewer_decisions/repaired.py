#!/usr/bin/env python3
"""Print the opt-in 400k FourRooms command. Stock and the original study stay unchanged."""

import argparse
import shlex

import locked


def arguments(first, count):
    # Learn all seven logits from the first update. Only the starting value
    # for Forward (action 2) changes. No action is ever masked or forced.
    return [*locked.arguments("shorter", first, count), "--action-bias", "0,0,1.5,0,0,0,0"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--learners", type=int, default=1)
    opts = p.parse_args()
    print(shlex.join(map(str, ["./metalpuffer", *arguments(opts.seed, opts.learners), "--jsonl", "-"])))
