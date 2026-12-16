#!/usr/bin/env python3
"""Analyze the B learning-quality study (see PLAN.md). Usage: h2h_analyze.py [--training-only] > report.md

Reads train/<cond>_s<seed>_B_1.out and .jsonl.gz (bench.sh), matched.csv and rr.csv (h2h_eval.py).
Seeds are the units throughout; games only set each seed's score.
"""
import csv
import gzip
import json
import math
import os
import random
import re
import statistics
import sys

from h2h_stats import bca_ci, bradley_terry, holm, score_to_elo, signflip_p, snapped, summarize_paired

H2H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = list(range(1000, 1048))
CONDS = ["A0", "F", "FL", "FS"]
LABEL = {"A0": "baseline cb1ab54", "F": "final 1132756", "FL": "final, MP_CPU_LAG=0",
         "FS": "final, MP_CPU_SHARE=0 (= 9478414)"}
FINAL_RE = re.compile(r"Finished duel_arena .*steps=(\d+) \| time=([\d.]+)s \| Total SPS=(\d+)(?: \| Trained SPS=(\d+))?"
                      r" .*Elo=(\d+) \(pool=\d+\) \| win_rate=([\d.]+) \| ko_rate=([\d.]+)")
UPPER_ELO = 1800          # B's training Elo ends either below ~1650 or above ~1800 (pilot)
PERM_CROSSED = 20_000
BOOT_CROSSED = 10_000


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}" if x < 0 or nd < 0 else f"{x:.{nd}f}"


def read_traj(path: str) -> list:
    with gzip.open(path, "rt") as f:
        return [(r["iter"], r["steps"], r["elo"]) for r in (json.loads(line) for line in f if line.strip())]


def read_compact_traj(name: str = "elo_traj.csv.gz") -> dict:
    """The compact trajectories (extract_traj.py): the iterations the analysis reads, for when the JSONL logs are
    absent."""
    path = os.path.join(H2H, name)
    if not os.path.exists(path):
        return {}
    out = {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            out.setdefault((r["cond"], int(r["seed"])), []).append((int(r["iter"]), int(r["steps"]), float(r["elo"])))
    return out


def load_training(conds: tuple = tuple(CONDS), train_dir: str = "train", compact_name: str = "elo_traj.csv.gz") -> dict:
    runs = {}
    compact = read_compact_traj(compact_name)
    for c in conds:
        for s in SEEDS:
            base = os.path.join(H2H, train_dir, f"{c}_s{s}_B_1")
            with open(base + ".out") as f:
                m = FINAL_RE.search(f.read())
            if m is None:
                raise SystemExit(f"no final line in {base}.out")
            steps, secs, sps, tsps, elo, wr, ko = m.groups()
            traj = read_traj(base + ".jsonl.gz") if os.path.exists(base + ".jsonl.gz") else compact[(c, s)]
            runs[(c, s)] = {"steps": int(steps), "secs": float(secs), "sps": int(sps),
                             "trained_sps": int(tsps) if tsps else None,
                            "elo": int(elo), "win_rate": float(wr), "ko": float(ko), "traj": traj}
    if len({(r["traj"][-1][0], r["traj"][-1][1]) for r in runs.values()}) != 1:
        raise SystemExit("the runs did not end at the same iteration and step")
    return runs


def load_evals(name: str) -> dict:
    rows = {}
    with open(os.path.join(H2H, name)) as f:
        for r in csv.DictReader(f):
            k = (r["x"], r["y"], r["mode"])
            if k in rows:
                raise SystemExit(f"duplicate eval {k} in {name}")
            rows[k] = {f: float(r[f]) for f in ("score", "ko_rate", "seat0_win", "seat0_loss", "mean_len")}
    return rows


def pooled(rows: dict, a: str, b: str, mode: str) -> dict:
    """a's results against b over both seat orders (equal games each)."""
    r1, r2 = rows[(a, b, mode)], rows[(b, a, mode)]
    win = 0.5 * (r1["seat0_win"] + r2["seat0_loss"])
    loss = 0.5 * (r1["seat0_loss"] + r2["seat0_win"])
    timeout = 1.0 - 0.5 * (r1["ko_rate"] + r2["ko_rate"])
    return {"score": 0.5 * (r1["score"] + 1.0 - r2["score"]), "win": win, "loss": loss,
            "draw": 1.0 - win - loss, "timeout": timeout, "seat0": 0.5 * (r1["score"] + r2["score"])}


def describe(xs: list[float], nd: int = 0) -> str:
    q = statistics.quantiles(xs, n=4)
    return (f"mean {statistics.fmean(xs):.{nd}f}, median {statistics.median(xs):.{nd}f}, "
            f"quartiles {q[0]:.{nd}f}-{q[2]:.{nd}f}, range {min(xs):.{nd}f}-{max(xs):.{nd}f}")


def paired_line(name: str, d: list[float], unit: str, nd: int, centre: float = 0.0, n_mc: int = 200_000) -> str:
    r = summarize_paired(d, n_mc)
    lo, hi = r["ci_bca"]
    tlo, thi = r["ci_t"]
    return (f"| {name} | {centre + r['mean']:.{nd}f} | {centre + lo:.{nd}f} to {centre + hi:.{nd}f} | "
            f"{centre + tlo:.{nd}f} to {centre + thi:.{nd}f} | {r['p_signflip']:.4f} | {r['p_t']:.4f} | "
            f"{r['p_wilcoxon']:.4f} | {r['n_pos']}/{r['n_nonzero']} ({r['p_sign']:.4f}) |"), r


def midranks(v: list[float]) -> list[float]:
    """Ranks from 1, with tied values (equal after snapping off float noise) sharing their mean rank."""
    v = snapped(v)
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = midranks(x), midranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def trained_sps(rs: list) -> str:
    vals = [r["trained_sps"] for r in rs if r["trained_sps"] is not None]
    return f"{statistics.median(vals) / 1e6:.2f}M" if vals else "not printed"


def histogram(groups: dict, width: float) -> None:
    """Counts per bin for each group, side by side (a text histogram)."""
    lo = math.floor(min(min(v) for v in groups.values()) / width) * width
    hi = max(max(v) for v in groups.values())
    print("| bin | " + " | ".join(groups) + " |")
    print("|---|" + "---|" * len(groups))
    edge = lo
    while edge <= hi:
        counts = [sum(1 for x in v if edge <= x < edge + width) for v in groups.values()]
        print(f"| {edge:.0f} to {edge + width:.0f} | " + " | ".join(f"{c} {'#' * c}" for c in counts) + " |")
        edge += width


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant pair counts."""
    n, k = b + c, min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def section_training(runs: dict) -> None:
    print("## Training runs\n")
    print("| condition | runs | steps | median SPS (trained) | median wall s | training Elo | Elo >= 1800 | ko_rate |")
    print("|---|---|---|---|---|---|---|---|")
    for c in CONDS:
        rs = [runs[(c, s)] for s in SEEDS]
        steps = sorted({r["steps"] for r in rs})
        print(f"| {LABEL[c]} | {len(rs)} | {','.join(map(str, steps))} | "
              f"{statistics.median(r['sps'] for r in rs) / 1e6:.2f}M ({trained_sps(rs)}) | "
              f"{statistics.median(r['secs'] for r in rs):.2f} | {describe([r['elo'] for r in rs])} | "
              f"{sum(r['elo'] >= UPPER_ELO for r in rs)}/{len(rs)} | {min(r['ko'] for r in rs):.3f}-"
              f"{max(r['ko'] for r in rs):.3f} |")
    print("\nTraining Elo, paired by seed (each condition minus the baseline; seeds are the units):\n")
    print("| contrast | mean diff | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above (sign test p) |")
    print("|---|---|---|---|---|---|---|---|")
    for c in ("F", "FL", "FS"):
        line, _ = paired_line(f"{c} - A0", [runs[(c, s)]["elo"] - runs[("A0", s)]["elo"] for s in SEEDS], "", 0)
        print(line)
    for c1, c2 in (("F", "FS"), ("F", "FL"), ("FL", "FS")):
        line, _ = paired_line(f"{c1} - {c2}", [runs[(c1, s)]["elo"] - runs[(c2, s)]["elo"] for s in SEEDS], "", 0)
        print(line)
    print("\nTraining Elo distribution (runs per 100-Elo bin):\n")
    histogram({LABEL[c]: [runs[(c, s)]["elo"] for s in SEEDS] for c in CONDS}, 100)
    print("\nRuns ending in the upper group (Elo >= 1800), paired by seed (exact McNemar test):\n")
    for c in ("F", "FL", "FS"):
        up = lambda cc, s: runs[(cc, s)]["elo"] >= UPPER_ELO
        b = sum(1 for s in SEEDS if up("A0", s) and not up(c, s))
        cc_ = sum(1 for s in SEEDS if up(c, s) and not up("A0", s))
        print(f"- {c} vs A0: A0 upper and {c} lower at {b} seeds, the reverse at {cc_}; p = {mcnemar_p(b, cc_):.4f}")
    print("\nTraining Elo along the run, each condition minus A0 at the same step, paired by seed "
          "(mean, 95% BCa CI, sign-flip p):\n")
    print("| steps | " + " | ".join(f"{c} - A0" for c in ("F", "FL", "FS")) + " |")
    print("|---|---|---|---|")
    for frac in TRAJ_FRACS:
        cells = []
        for c in ("F", "FL", "FS"):
            d = [elo_at(runs[(c, s)]["traj"], frac) - elo_at(runs[("A0", s)]["traj"], frac) for s in SEEDS]
            lo, hi = bca_ci(d)
            cells.append(f"{statistics.fmean(d):+.0f} ({lo:+.0f} to {hi:+.0f}), p {signflip_p(d):.3f}")
        steps = point_at(runs[("A0", SEEDS[0])]["traj"], frac)[1]
        print(f"| {steps / 1e6:.0f}M | " + " | ".join(cells) + " |")


TRAJ_FRACS = (0.125, 0.25, 0.5, 0.75, 1.0)


def point_at(traj: list, frac: float) -> tuple:
    """(iter, steps, elo) after the given share of the run's iterations; every run logs every iteration."""
    target = round(frac * traj[-1][0])
    for point in traj:
        if point[0] == target:
            return point
    raise SystemExit(f"iteration {target} missing from a trajectory")


def elo_at(traj: list, frac: float) -> float:
    return point_at(traj, frac)[2]


def section_matched(m: dict, runs: dict) -> None:
    print("\n## Same-seed head-to-head\n")
    print("Score = wins + half the draws, both seat orders pooled. Mean over 48 seeds; H0: 0.500.\n")
    contrasts = [("F", "A0"), ("FS", "A0"), ("FL", "A0"), ("F", "FS"), ("F", "FL"), ("FL", "FS")]
    for mode in ("stoch", "det"):
        print(f"\n### {'Stochastic (primary)' if mode == 'stoch' else 'Deterministic (argmax)'}\n")
        print("| first vs second | mean score | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | "
              "seeds above 0.5 (sign test p) | Holm p (isolation) |")
        print("|---|---|---|---|---|---|---|---|---|")
        results = []
        for a, b in contrasts:
            sc = [pooled(m, f"{a}_s{s}", f"{b}_s{s}", mode)["score"] for s in SEEDS]
            primary = (a, b, mode) == ("F", "A0", "stoch")
            line, r = paired_line(f"{a} vs {b}", [x - 0.5 for x in sc], "", 3, centre=0.5,
                                  n_mc=1_000_000 if primary else 200_000)
            results.append((a, b, line, r))
        holm_p = holm([r["p_signflip"] for a, b, _, r in results[1:]])
        for i, (a, b, line, r) in enumerate(results):
            print(line + (" primary |" if i == 0 else f" {holm_p[i - 1]:.4f} |"))
        print("\n| first vs second | Elo equivalent of the mean score (95% CI, BCa) | wins | draws (of which timeouts) | "
              "losses | seat 0's mean score |")
        print("|---|---|---|---|---|---|")
        for a, b, _, r in results:
            ps = [pooled(m, f"{a}_s{s}", f"{b}_s{s}", mode) for s in SEEDS]
            lo, hi = r["ci_bca"]
            mean = lambda k: statistics.fmean(p[k] for p in ps)
            print(f"| {a} vs {b} | {score_to_elo(0.5 + r['mean']):+.1f} ({score_to_elo(0.5 + lo):+.1f} to "
                  f"{score_to_elo(0.5 + hi):+.1f}) | {mean('win'):.3f} | {mean('draw'):.3f} ({mean('timeout'):.3f}) | "
                  f"{mean('loss'):.3f} | {mean('seat0'):.3f} |")
    sc = [pooled(m, f"F_s{s}", f"A0_s{s}", "stoch")["score"] for s in SEEDS]
    print("\nPer-seed F vs A0 scores (stochastic), seeds 1000-1047 in order:\n")
    print(" ".join(f"{x:.3f}" for x in sc))
    de = [runs[("F", s)]["elo"] - runs[("A0", s)]["elo"] for s in SEEDS]
    print(f"\nSpearman correlation across seeds between F - A0 training Elo and F's head-to-head score: "
          f"{spearman(de, sc):+.3f}")


def crossed_table(S: dict, F: list, A: list) -> dict:
    """V[(fi, fj)][i][j]: score of seed i's agent labelled F against seed j's agent labelled A0, when seed i's
    labels are swapped if fi == 1 and seed j's if fj == 1 (fi == fj when i == j)."""
    n = len(F)
    V = {(fi, fj): [[0.0] * n for _ in range(n)] for fi in (0, 1) for fj in (0, 1)}
    for i in range(n):
        for j in range(n):
            x, y = (F[i], A[i]), (A[j], F[j])
            for fi in (0, 1):
                for fj in (0, 1):
                    if i != j or fi == fj:
                        V[(fi, fj)][i][j] = S[(x[fi], y[fj])]
    return V


def crossed_mean(V: dict, flips: list) -> float:
    """Mean score of every F-labelled agent against every A0-labelled agent under the given label swaps."""
    n = len(flips)
    return sum(V[(flips[i], flips[j])][i][j] for i in range(n) for j in range(n)) / (n * n)


def section_round_robin(rr: dict, m: dict, runs: dict) -> None:
    agents = [f"{c}_s{s}" for c in ("A0", "F") for s in SEEDS]
    pair, S = {}, {}
    for i, a in enumerate(agents):
        for b in agents[i + 1:]:
            p = pooled(rr, a, b, "stoch")
            pair[(a, b)] = (p["score"], 2 * 81920)
            S[(a, b)], S[(b, a)] = p["score"], 1.0 - p["score"]
    elo = bradley_terry(agents, pair)
    shift = statistics.fmean(elo[f"A0_s{s}"] for s in SEEDS)
    elo = {a: v - shift for a, v in elo.items()}
    print("\n## Round robin: all 96 A0 and F agents (stochastic, both seat orders)\n")
    print("Bradley-Terry ratings on one Elo scale, shifted so the mean baseline agent is 0:\n")
    for c in ("A0", "F"):
        print(f"- {LABEL[c]}: {describe([elo[f'{c}_s{s}'] for s in SEEDS], 0)}")
    print()
    histogram({LABEL[c]: [elo[f"{c}_s{s}"] for s in SEEDS] for c in ("A0", "F")}, 25)
    line, _ = paired_line("F - A0 rating", [elo[f"F_s{s}"] - elo[f"A0_s{s}"] for s in SEEDS], "", 1)
    print("\n| contrast | mean diff | 95% CI (BCa) | 95% CI (t) | p sign-flip | p t-test | p Wilcoxon | seeds above (sign test p) |")
    print("|---|---|---|---|---|---|---|---|")
    print(line)
    # Every F agent against every A0 agent; permutation swaps the two labels within seeds.
    n = len(SEEDS)
    F = [f"F_s{s}" for s in SEEDS]
    A = [f"A0_s{s}" for s in SEEDS]
    V = crossed_table(S, F, A)
    obs = crossed_mean(V, [0] * n)
    rng = random.Random(99)
    extreme = 0
    for _ in range(PERM_CROSSED):
        if abs(crossed_mean(V, [rng.getrandbits(1) for _ in range(n)]) - 0.5) >= abs(obs - 0.5) - 1e-12:
            extreme += 1
    boots = []
    for _ in range(BOOT_CROSSED):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(statistics.fmean(S[(F[i], A[j])] for i in idx for j in idx))
    boots.sort()
    print(f"\nEvery F agent against every A0 agent (2304 pairings): mean score {obs:.4f} "
          f"(Elo {score_to_elo(obs):+.1f}); 95% CI over seeds (two-way bootstrap) {boots[int(0.025 * BOOT_CROSSED)]:.4f} "
          f"to {boots[int(0.975 * BOOT_CROSSED) - 1]:.4f}; permutation p (labels swapped within seeds, "
          f"{PERM_CROSSED} draws) {(extreme + 1) / (PERM_CROSSED + 1):.4f}")
    same = [(pooled(m, f"F_s{s}", f"A0_s{s}", "stoch")["score"], S[(f"F_s{s}", f"A0_s{s}")]) for s in SEEDS]
    print(f"\nRepeat check: the 48 same-seed F vs A0 matchups were played twice with different eval seeds; "
          f"mean absolute difference {statistics.fmean(abs(a - b) for a, b in same):.4f}, largest "
          f"{max(abs(a - b) for a, b in same):.4f}.")
    tr = [runs[(a.split('_s')[0], int(a.split('_s')[1]))]["elo"] for a in agents]
    print(f"\nSpearman correlation between an agent's training Elo and its round-robin rating: all 96 "
          f"{spearman(tr, [elo[a] for a in agents]):+.3f}; A0 only {spearman(tr[:n], [elo[a] for a in A]):+.3f}; "
          f"F only {spearman(tr[n:], [elo[a] for a in F]):+.3f}")
    seat0 = statistics.fmean(0.5 * (rr[(a, b, 'stoch')]['score'] + rr[(b, a, 'stoch')]['score'])
                             for i, a in enumerate(agents) for b in agents[i + 1:])
    print(f"\nSeat 0's mean score over all round-robin games: {seat0:.4f}")


def main() -> None:
    runs = load_training()
    section_training(runs)
    if "--training-only" in sys.argv[1:]:
        return
    if os.path.exists(os.path.join(H2H, "matched.csv")):
        m = load_evals("matched.csv")
        section_matched(m, runs)
        if os.path.exists(os.path.join(H2H, "rr.csv")):
            section_round_robin(load_evals("rr.csv"), m, runs)


if __name__ == "__main__":
    main()
