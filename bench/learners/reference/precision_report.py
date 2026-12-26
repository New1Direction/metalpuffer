"""Paired inferential checks for the independent policy path."""
import numpy as np

from games import GAMES, N, TASKS, table, row, LABELS, insist
from quality import GATES

REPLICATES = 20_000


def metrics(t,x,counts):
    insist(x.shape==(N,4) and counts.shape==(N,5) and np.isfinite(x).all(),"score matrix")
    rng = np.random.Generator(np.random.PCG64(8_210_001+t))
    samples = []
    for i in range(0,REPLICATES,256):
        index = rng.integers(N,size=(min(256,REPLICATES-i),N))
        samples.append(x[index].mean(axis=1))
    a,b,c,d = np.vstack(samples).T
    ratio = np.quantile(a/c,[.025,.975]) if (c>0).all() else None
    change = np.quantile(b-d,[.025,.975])
    r,s,u,v = x.mean(axis=0)
    passed = ratio is not None and ratio[0]>=.98 and change[0]>=-.02 and min(s,v)>=GATES[t]
    return dict(cpu_reward=r,cpu_success=s,metal_reward=u,metal_success=v,
                ratio=ratio,delta=change,passed=passed,totals=counts.sum(axis=0),
                changed=int(np.count_nonzero(counts[:,0])),solved=int((x[:,1]>=GATES[t]).sum()))


def bounds(a,coef=1):
    if a is None:
        return "inconclusive"
    return f"[{a[0]*coef:.6f}, {a[1]*coef:.6f}]"


def report(records):
    insist(sorted(records)==list(range(16)),"incomplete experiment")
    rows = [records[i] for i in range(16)]
    changed,score,won,ng,nc = np.stack([r["totals"] for r in rows]).sum(axis=0)
    passed = sum(r["passed"] for r in rows)
    total = N*GAMES*len(rows)
    verdict = ("The action sequences differ. These inference paths are not bit-equivalent."
               if changed else "All observed action sequences agreed. This does not prove bitwise equivalence.")
    out = ["# Independent CPU inference in Farama MiniGrid","",
           f"**{total-changed:,} of {total:,} action sequences matched.** "
           f"Across 8,192 trained policies the two paths differed on {score:,} "
           f"episode {'reward' if score==1 else 'rewards'} and {won:,} win indicators. "
           f"{verdict} The CPU "
           f"evaluation took {nc:,} decisions and the Metal evaluation took {ng:,}. "
           f"The additional quality check passed for **{passed}/16 tasks**.","",
           "[Protocol](experiments/PLAN.md#independent-cpu-policy-evaluation) · "
           "[Sampling diagnostic](THRESHOLDS.md) · "
           "[Exact same-action replay](GAMES.md)","",
           "The [Python controller](reference/policy.py) consumes only direction, "
           "mission text and image from the pinned Farama package. Memory receives the "
           "original egocentric view. The other tasks use FullyObsWrapper. The controller "
           "reconstructs the spatial input, episodic features and recurrent state from reset. "
           "It uses the original evaluation seeds and integer draws, without reading "
           "the actions, absorbing states or rewards from the original run.","",
           "Each master array must match the weight digest in the first registered "
           "study. Both implementations round stored inputs, matrices and layer "
           "outputs to binary16. This independent implementation uses NumPy binary64 "
           "accumulation, nonlinearities, recurrent carry and categorical probabilities. "
           "The Metal implementation uses binary32 there. Small numerical differences "
           "can move a draw across an action boundary and change all subsequent observations. "
           "The first difference file includes the decision number, uniform draw and "
           "CPU cumulative probabilities. It does not identify an individual instruction "
           "as the cause.","",
           "The two systems must still give the same reward, termination and "
           "truncation on every matching action sequence. See the [separate replay](GAMES.md) "
           "for all GPU action sequences, including games that diverge under resampling. "
           "This diagnostic never substitutes CPU results for native measurements.","",
           "## Differences by task","",
           "Each row covers 512 policies with 100 episodes each. Policies and tapes "
           "count any difference in actions. Score counts any change in reward after "
           "binary32 rounding. Win counts changes to the win indicator. The counts can overlap.",""]
    out += table("Task|Policies|Tapes|Score|Win|Metal decisions|CPU decisions")
    for t,r in enumerate(rows):
        link = LABELS[t]
        out.append(row(link,r["changed"],*[f"{v:,}" for v in r["totals"]]))
    out += ["","## Sensitivity of learning outcomes","",
            "Each confidence interval uses 20,000 paired resamples of entire policies. "
            "The protocol requires both mean success rates to meet the task threshold, "
            "a lower confidence bound of 0.98 for CPU / Metal mean return and a lower "
            "bound of −2 percentage points for CPU minus Metal success. This compares "
            "inference on the same exports. The training non-inferiority test remains "
            "in [the paired quality report](QUALITY.md).",""]
    out += table("Task|Metal return|CPU return|Metal wins %|CPU wins %|CPU reach / 512|95% return ratio CI|95% wins Δ CI (pp)|Gate")
    for t,r in enumerate(rows):
        out.append(row(LABELS[t],f'{r["metal_reward"]:.7f}',f'{r["cpu_reward"]:.7f}',
                       f'{r["metal_success"]*100:.4f}',f'{r["cpu_success"]*100:.4f}',r["solved"],
                       bounds(r["ratio"]),bounds(r["delta"],100),"pass" if r["passed"] else "miss"))
    out += ["","## Reproduction","",
            "The [replay instructions](EVIDENCE.md#game-and-inference-replay) generate new action records, model exports, CPU scores and rounding diagnostics. These raw files are omitted.",""]
    return "\n".join(out)
