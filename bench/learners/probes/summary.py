#!/usr/bin/env python3
"""Median single-stage measurements. No rate here is PPO throughput."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def analyze(source):
    groups = defaultdict(list)
    for line in source.read_text().splitlines():
        r = json.loads(line)
        if not r["exact"] or not r["seconds"]>0:
            raise ValueError(r)
        if r["probe"]=="projection":
            size = (r["policies"],r["hidden"])
            k = (r["probe"],size,r["method"],r["workers"])
            r["rate"] = r["policies"]*r["rows"]*r["repeats"]/r["seconds"]
        elif r["probe"]=="worlds":
            k = (r["probe"],r["task"],r["method"],None)
            r["rate"] = r["lanes"]*r["ticks"]/r["seconds"]
        else:
            raise ValueError(r)
        groups[k].append(r)
    result = []
    for (kind,size,label,workers),data in sorted(groups.items()):
        if [x["rep"] for x in data]!=[-1,0,1,2,3,4]:
            raise ValueError((kind,size,label))
        rates = [r["rate"]*1e-6 for r in data[1:]]
        item = dict(probe=kind,size=size,method=label,threads=workers,median=median(rates),
                    minimum=min(rates),maximum=max(rates),rates=rates)
        if kind=="worlds":
            item.update(bytes_per_lane=data[0]["bytes_per_lane"])
        result.append(item)
        print(f'{kind:11} {str(size):10} {label:10} {str(workers):5} {median(rates):9.2f} million rows/s')
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--json",type=Path)
    args = p.parse_args()
    rows = analyze(args.source)
    if args.json:
        with args.json.open("x") as f:
            json.dump(rows,f,indent=1,allow_nan=False)
            print(file=f)
