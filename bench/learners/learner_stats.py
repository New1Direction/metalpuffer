"""Statistical estimands for the registered learner-paired design."""
from math import ceil
import numpy as np

from quality import POINTS, GATES

RESAMPLES = 20_000
RNG = 712901


def describe(x):
    x = np.asarray(x,dtype=float)
    n = len(x)
    return dict(mean=float(x.mean()),median=float(np.median(x)),sd=float(x.std(ddof=1)),
                variance=float(x.var(ddof=1)),minimum=float(x.min()),maximum=float(x.max()),
                p10=float(np.quantile(x,.1)),p90=float(np.quantile(x,.9)),
                worst_decile=float(np.sort(x)[:ceil(.1*n)].mean()))


def paired(matrix,seed):
    """Resample complete seed pairs. Do not resample episodes as policies."""
    x = np.asarray(matrix,dtype=float)
    gen = np.random.default_rng(seed)
    estimates = []
    for start in range(0,RESAMPLES,256):
        idx = gen.integers(len(x),size=(min(256,RESAMPLES-start),len(x)))
        estimates.append(x[idx].mean(axis=1))
    draws = np.vstack(estimates)
    def ci(x):
        return np.quantile(x,[.025,.975]).tolist()
    ratio = None
    if x[:,2].mean()>0 and (draws[:,2]>0).all():
        ratio = ci(draws[:,0]/draws[:,2])
    return dict(mean_return=ci(draws[:,0]),mean_success=ci(draws[:,1]),
                return_ratio=ratio,success_difference=ci(draws[:,1]-draws[:,3]),
                return_vs_uniform=ci(draws[:,0]-draws[:,4]),
                return_vs_initial=ci(draws[:,0]-draws[:,5]))


def compare(policies,keys,task,step):
    def column(arm,metric):
        at = step if arm in ("single","population") else 0
        return np.array([policies[arm][(seed,at)][metric] for seed in keys])
    x = np.stack([column(arm,"eval_"+metric) for arm in ("population","single")
                  for metric in ("return","success")] +
                 [column(arm,"eval_return") for arm in ("uniform","initial")],axis=1)
    pop,ps,solo,ss,uniform,initial = x.mean(axis=0).tolist()
    interval = paired(x,RNG+task*100+POINTS.index(step))
    effect = dict(return_ratio=pop/solo if solo>0 else None,success_difference=ps-ss)
    relative = (interval["return_ratio"] is not None and interval["return_ratio"][0]>=.98
                and interval["success_difference"][0]>=-.02)
    absolute = (min(ps,ss)>=GATES[task] and min(pop,solo)>uniform)
    return dict(n=len(keys),at=step,task=task,absolute=absolute,noninferior=relative,
                passes=absolute and relative,margin=effect,ci=interval,
                beats_initial=min(pop,solo)>initial,goal=GATES[task],
                sequential_return=solo,sequential_success=ss,uniform_return=uniform,initial_return=initial,
                uniform_success=float(column("uniform","eval_success").mean()),
                initial_success=float(column("initial","eval_success").mean()),
                metrics={k:describe(column("population",k)) for k in
                         ("eval_return","eval_success","entropy","grad_norm","clip_fraction","train_return")},
                successes=int((x[:,1]>=GATES[task]).sum()),zero_win=int((x[:,1]==0).sum()))


def crossings(policies,keys,task,arm,wall):
    """Discrete first passage. All learners use the same steps and censor at 1M."""
    rows = policies[arm]
    hits = []
    for seed in keys:
        at = next((t for t in POINTS if rows[seed,t]["eval_success"]>=GATES[task]),None)
        if at is not None:
            hits.append((at,rows[seed,at]["train_s"],wall[arm][seed,at]))
    def middle(k):
        # The unconditional lower median. Right-censored times preclude
        # ranking different standalone clocks. Only the common step axis
        # and population clock use this function.
        m = ceil(len(keys)*.5)
        return sorted(h[k] for h in hits)[m-1] if len(hits)>=m else None
    hit_curve = [(int(t),sum(h[0]<=t for h in hits)/len(keys)) for t in POINTS]
    return dict(hit=len(hits),censored=len(keys)-len(hits),median_steps=middle(0),curve=hit_curve,
                median_train=middle(1) if arm=="population" else None,
                median_verified=middle(2) if arm=="population" else None,
                observed_only={key:describe([h[k] for h in hits])
                               for k,key in enumerate(["steps","train","verified"])} if len(hits)>1 else {})
