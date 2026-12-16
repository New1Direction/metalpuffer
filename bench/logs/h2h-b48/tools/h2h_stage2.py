#!/usr/bin/env python3
"""Follow-up (PLAN.md, "Follow-up"): does the deferred part cost strength through staleness or through the CPU's
larger part of the update? FC = final with MP_CPU_SHARE=0.62 MP_CPU_LAG=0. Usage: h2h_stage2.py > stage2.md
Reads train_fc/ and fc.csv besides stage 1's data."""
import csv
import os
import statistics
import sys

from h2h_analyze import (H2H, LABEL, SEEDS, load_evals, load_training, paired_line, pooled, score_to_elo, trained_sps,
                         describe, UPPER_ELO)
from h2h_explore import LOW_ELO, elo_at_iter
from h2h_stats import bca_ci, holm, signflip_p, summarize_paired

EARLY_ITERS = (160, 288, 384, 576, 768)   # 21M-101M steps
ALL_ITERS = EARLY_ITERS + (1152, 1728, 2289)


def main() -> int:
    runs = load_training()
    runs.update(load_training(("FC",), "train_fc", "elo_traj_fc.csv.gz"))
    LABEL["FC"] = "final, MP_CPU_SHARE=0.62 MP_CPU_LAG=0"
    fc = [runs[("FC", s)] for s in SEEDS]
    print("## Follow-up: CPU's part without staleness (FC)\n")
    print(f"- {len(fc)} runs, steps {sorted({r['steps'] for r in fc})}, median SPS "
          f"{statistics.median(r['sps'] for r in fc) / 1e6:.2f}M ({trained_sps(fc)} trained), ko_rate "
          f"{min(r['ko'] for r in fc):.3f}-{max(r['ko'] for r in fc):.3f}")
    print(f"- training Elo: {describe([r['elo'] for r in fc])}; Elo >= {UPPER_ELO}: "
          f"{sum(r['elo'] >= UPPER_ELO for r in fc)}/48; low mode (< {LOW_ELO}): "
          f"{sum(r['elo'] < LOW_ELO for r in fc)}/48")
    pairs = (("F", "FC"), ("FC", "FS"), ("FC", "FL"), ("FC", "A0"))
    print("\nTraining Elo differences along the run, paired by seed (mean, 95% BCa CI, sign-flip p):\n")
    print("| iteration (steps) | " + " | ".join(f"{a} - {b}" for a, b in pairs) + " |")
    print("|---|" + "---|" * len(pairs))
    for it in ALL_ITERS:
        cells = []
        for a, b in pairs:
            d = [elo_at_iter(runs[(a, s)]["traj"], it) - elo_at_iter(runs[(b, s)]["traj"], it) for s in SEEDS]
            lo, hi = bca_ci(d, n_boot=20_000)
            cells.append(f"{statistics.fmean(d):+.0f} ({lo:+.0f} to {hi:+.0f}), p {signflip_p(d):.4f}")
        print(f"| {it} ({it * 131072 / 1e6:.0f}M) | " + " | ".join(cells) + " |")
    m = load_evals("fc.csv")
    for mode in ("stoch", "det"):
        print(f"\n### Head to head, {'stochastic (primary)' if mode == 'stoch' else 'deterministic'}\n")
        print("| first vs second | mean score | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | "
              "seeds above 0.5 (sign test p) | Holm p (F vs FC, FC vs FS) | Elo equivalent |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        res = []
        for a, b in pairs:
            sc = [pooled(m, f"{a}_s{s}", f"{b}_s{s}", mode)["score"] for s in SEEDS]
            line, r = paired_line(f"{a} vs {b}", [x - 0.5 for x in sc], "", 3, centre=0.5)
            res.append((line, r))
        adj = holm([res[0][1]["p_signflip"], res[1][1]["p_signflip"]])
        for i, (line, r) in enumerate(res):
            holm_cell = f"{adj[i]:.4f}" if i < 2 else "descriptive"
            print(f"{line} {holm_cell} | {score_to_elo(0.5 + r['mean']):+.1f} |")
    pooled_comparisons(m)
    clip_and_kl()
    seat_bias()
    return 0


def seat_bias() -> None:
    """Seat 0's mean score over every eval of the study (PLAN.md): each matchup's two seat orders averaged."""
    vals = []
    for name in ("matched.csv", "rr.csv", "fc.csv"):
        rows = load_evals(name)
        vals += [0.5 * (r["score"] + rows[(y, x, mode)]["score"]) for (x, y, mode), r in rows.items() if x < y]
    print(f"\nSeat 0's mean score over all {2 * len(vals)} evals: {statistics.fmean(vals):.4f} "
          f"(Elo {score_to_elo(statistics.fmean(vals)):+.1f})")


def pooled_comparisons(m: dict) -> None:
    """Exploratory (not in the plan): one agent's mean score against several conditions' agents at the same seed."""
    m = dict(m)
    m.update(load_evals("matched.csv"))
    print("\n### Exploratory: F against several conditions at once (stochastic)\n")
    print("| comparison | mean score | 95% CI (t) | Elo (95% CI) | p sign-flip | p Wilcoxon | seeds above 0.5 (sign test p) |")
    print("|---|---|---|---|---|---|---|")
    rows = (("F vs the mean of A0, FS, FL, FC", "F", ("A0", "FS", "FL", "FC")),
            ("F vs the mean of FL, FC (nothing stale)", "F", ("FL", "FC")),
            ("A0 vs the mean of FS, FL, FC", "A0", ("FS", "FL", "FC")))
    for label, x, opps in rows:
        sc = [statistics.fmean(pooled(m, f"{x}_s{s}", f"{c}_s{s}", "stoch")["score"] for c in opps) for s in SEEDS]
        r = summarize_paired([v - 0.5 for v in sc], 1_000_000)
        lo, hi = r["ci_t"]
        print(f"| {label} | {0.5 + r['mean']:.4f} | {0.5 + lo:.4f} to {0.5 + hi:.4f} | "
              f"{score_to_elo(0.5 + r['mean']):+.1f} ({score_to_elo(0.5 + lo):+.1f} to {score_to_elo(0.5 + hi):+.1f}) | "
              f"{r['p_signflip']:.4f} | {r['p_wilcoxon']:.4f} | {r['n_pos']}/{r['n_nonzero']} ({r['p_sign']:.4f}) |")


def clip_and_kl() -> None:
    """Logged clip fraction and approximate KL (they count the CPU's samples too), means per run, paired by seed."""
    summ = {}
    for name in ("run_summary.csv", "run_summary_fc.csv"):
        with open(os.path.join(H2H, name)) as f:
            for r in csv.DictReader(f):
                summ[(r["cond"], int(r["seed"]))] = {k: float(v) for k, v in r.items() if k not in ("cond", "seed")}
    print("\n### Clip fraction and approximate KL, means per run (iterations 1-768 = the first 101M steps)\n")
    print("| condition | clipfrac, first 101M | clipfrac, whole run | KL, first 101M | KL, whole run |")
    print("|---|---|---|---|---|")
    for c in ("A0", "F", "FL", "FS", "FC"):
        vals = [summ[(c, s)] for s in SEEDS]
        mean = lambda k: statistics.fmean(v[k] for v in vals)
        print(f"| {c} | {mean('clipfrac_early'):.5f} | {mean('clipfrac_all'):.5f} | {mean('kl_early'):.6f} | "
              f"{mean('kl_all'):.6f} |")
    print()
    for x, y in (("F", "FL"), ("F", "FC"), ("FL", "FS"), ("FC", "FS"), ("FS", "A0")):
        for k in ("clipfrac_early", "kl_early"):
            d = [summ[(x, s)][k] - summ[(y, s)][k] for s in SEEDS]
            print(f"- {k} {x} - {y}: {statistics.fmean(d):+.6f}, {x} higher at {sum(v > 0 for v in d)}/48, "
                  f"sign-flip p {signflip_p(d):.4f}")


if __name__ == "__main__":
    sys.exit(main())
