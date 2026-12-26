"""Fixed, seeded development search over initial logits, no environment feedback."""
import argparse
import random
from campaign import emit, metadata, output, run, settings


def samples(n):
    gen = random.Random(2740)
    # Specify initial preferences when a primitive is feasible, and a
    # common baseline for all interaction actions. No action masking.
    for _ in range(n):
        base = gen.choice([-4,-3,-2,-1])
        tilt = gen.choice([0,.35,-.35,.75,-.75])
        forward = gen.uniform(1.0,3.5)
        wanted = (forward,gen.uniform(-.25,2.75),forward-gen.uniform(.3,4),gen.uniform(.25,3.75))
        gains = [round(max(0,min(8,(x-base)/.964)),3) for x in wanted]
        yield gains,[tilt,-tilt]+[base]*5


def spec(gains,biases):
    return ["--encoder","objects","--zero-value-head","--interaction-gains",",".join(map(str,gains)),
            "--action-bias",",".join(map(str,biases))]


def main(args):
    ok = True
    scores = []
    with output(args.out) as f:
        emit(f,metadata())
        for i,(gains,biases) in enumerate(samples(args.count)):
            cmd = settings(15,2_081_000,32)+["--mode","eval","--layers",1,"--hidden",32]
            r = run(f,f"maze-{i}",cmd+spec(gains,biases)+args.flags,
                    extra=dict(task=15,index=i,gains=gains,biases=biases))
            ok &= r["ok"]
            if r["ok"]:
                scores.append((r["rows"][-1]["success"],i))
        emit(f,metadata())
    if not ok:
        raise SystemExit("Failures recorded")
    print("Best untrained success and indices",sorted(scores,reverse=True)[:5])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--count",type=int,default=192)
    p.add_argument("--flags",nargs=argparse.REMAINDER,default=[])
    main(p.parse_args())
