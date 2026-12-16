#!/usr/bin/env python3
"""Post-hoc look at the head-to-head results (not in the plan): split each seed's agents by mode.

B's agents end in one of two modes: a low one (round-robin rating near -210, training Elo near 1450) and a high
one. A seed's F vs A0 score then depends on whether both agents reached the same mode. Usage: h2h_explore.py
"""
import statistics
import sys

from h2h_analyze import CONDS, SEEDS, load_evals, load_training, pooled
from h2h_stats import bca_ci, score_to_elo, signflip_p, sign_test_p
from h2h_analyze import mcnemar_p

LOW_ELO = 1500   # training Elo below this = the low mode (checked against the round-robin clusters below)


def main() -> int:
    runs = load_training()
    m = load_evals("matched.csv")
    rr = load_evals("rr.csv")
    low = {(c, s): runs[(c, s)]["elo"] < LOW_ELO for c in CONDS for s in SEEDS}
    for c in CONDS:
        print(f"{c}: low mode at {sum(low[(c, s)] for s in SEEDS)}/48 seeds")
    # The training-Elo split must match the round-robin clusters (A0 and F agents).
    agents = [(c, s) for c in ("A0", "F") for s in SEEDS]
    mean_vs_all = {a: statistics.fmean(pooled(rr, f"{a[0]}_s{a[1]}", f"{b[0]}_s{b[1]}", "stoch")["score"]
                                        for b in agents if b != a) for a in agents}
    lo_scores = [mean_vs_all[a] for a in agents if low[a]]
    hi_scores = [mean_vs_all[a] for a in agents if not low[a]]
    print(f"mean round-robin score: low-mode agents {min(lo_scores):.3f}-{max(lo_scores):.3f}, "
          f"high-mode agents {min(hi_scores):.3f}-{max(hi_scores):.3f}")
    low_seeds = {c: {s for s in SEEDS if low[(c, s)]} for c in CONDS}
    print("seeds in the low mode under every condition:", sorted(set.intersection(*low_seeds.values())))
    print("seeds in the low mode under no condition:", 48 - len(set.union(*low_seeds.values())))
    for x, y in (("F", "A0"), ("F", "FL"), ("F", "FS"), ("FL", "A0"), ("FS", "A0"), ("FL", "FS")):
        groups = {}
        for s in SEEDS:
            key = ("low" if low[(x, s)] else "high") + "/" + ("low" if low[(y, s)] else "high")
            groups.setdefault(key, []).append(pooled(m, f"{x}_s{s}", f"{y}_s{s}", "stoch")["score"])
        b = len(groups.get("low/high", []))
        c_ = len(groups.get("high/low", []))
        same = groups.get("low/low", []) + groups.get("high/high", [])
        hh = groups.get("high/high", [])
        d = [v - 0.5 for v in hh]
        lo, hi = bca_ci(d)
        pos, nz, p_sign = sign_test_p(d)
        print(f"\n{x} vs {y} (stochastic), by mode ({x}/{y}):")
        for k in ("high/high", "low/low", "high/low", "low/high"):
            v = groups.get(k, [])
            if v:
                print(f"  {k}: {len(v)} seeds, mean score {statistics.fmean(v):.3f} (range {min(v):.3f}-{max(v):.3f})")
        print(f"  mode mismatches: {x} low and {y} high at {b} seeds, the reverse at {c_}; McNemar p = {mcnemar_p(b, c_):.3f}")
        print(f"  both high: mean {0.5 + statistics.fmean(d):.4f} (95% CI {0.5 + lo:.4f} to {0.5 + hi:.4f}; "
              f"Elo {score_to_elo(0.5 + statistics.fmean(d)):+.1f}), sign-flip p {signflip_p(d):.4f}, "
              f"{x} above 0.5 at {pos}/{nz} (sign p {p_sign:.4f})")
        if same:
            print(f"  same mode (both low or both high): mean {statistics.fmean(same):.4f} over {len(same)} seeds")
    early_trajectory(runs)
    return 0


TRAJ_ITERS = (32, 80, 160, 288, 384, 576, 768, 1152, 1728, 2289)  # all kept in elo_traj.csv.gz


def early_trajectory(runs: dict) -> None:
    """Training Elo differences, paired by seed, at iterations along the run (exploratory)."""
    print("\nTraining Elo differences along the run (mean, 95% BCa CI, sign-flip p):")
    pairs = (("F", "FL"), ("F", "A0"), ("FL", "A0"), ("FS", "A0"))
    print("| iteration (steps) | " + " | ".join(f"{a} - {b}" for a, b in pairs) + " |")
    print("|---|" + "---|" * len(pairs))
    for it in TRAJ_ITERS:
        cells = []
        for a, b in pairs:
            d = [elo_at_iter(runs[(a, s)]["traj"], it) - elo_at_iter(runs[(b, s)]["traj"], it) for s in SEEDS]
            lo, hi = bca_ci(d, n_boot=20_000)
            cells.append(f"{statistics.fmean(d):+.0f} ({lo:+.0f} to {hi:+.0f}), p {signflip_p(d):.4f}")
        print(f"| {it} ({it * 131072 / 1e6:.0f}M) | " + " | ".join(cells) + " |")


def elo_at_iter(traj: list, it: int) -> float:
    for point in traj:
        if point[0] == it:
            return point[2]
    raise SystemExit(f"iteration {it} missing from a trajectory")


if __name__ == "__main__":
    sys.exit(main())
