"""Recompute the paired and original unpaired comparisons from the pilot data."""
import csv
import math
import statistics
from itertools import combinations
from pathlib import Path

from h2h_stats import signflip_p, sign_test_p, t_test


def permutation_p(a, b):
    """Two-sided unpaired test for equal-sized groups, using integer thousandths."""
    x = [round(v * 1000) for v in a + b]
    total = sum(x)
    delta = abs(2 * sum(x[:len(a)]) - total)
    count = sum(abs(2 * sum(g) - total) >= delta for g in combinations(x, len(a)))
    return count / math.comb(len(x), len(a))


def main():
    runs = {}
    with (Path(__file__).resolve().parents[1] / "pilot.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            pairs = runs.setdefault((r["sweep"], r["metric"]), {})
            seed = int(r["seed"])
            if seed in pairs:
                raise ValueError(f"Duplicate seed {seed} in {r['sweep']}")
            pairs[seed] = float(r["before"]), float(r["after"])

    print("| sweep | before mean | after mean | after higher in | mean paired diff (95% CI, t) | "
          "p paired (exact sign-flip) | p sign test | p unpaired (quoted before) | r between builds |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (label, metric), pairs in runs.items():
        if set(pairs) != {*range(1, 12), 42}:
            raise ValueError(f"Missing or unexpected seeds for {label}")
        a, b = zip(*pairs.values())
        d = [y - x for x, y in zip(a, b)]
        _, _, ci = t_test(d)
        pos, nz, p_sign = sign_test_p(d)
        r = statistics.correlation(a, b)
        nd = 0 if metric == "Elo" else 3
        print(f"| {label} | {statistics.fmean(a):.{nd}f} | {statistics.fmean(b):.{nd}f} | {pos}/{nz} | "
              f"{statistics.fmean(d):+.{nd}f} ({ci[0]:+.{nd}f} to {ci[1]:+.{nd}f}) | {signflip_p(d):.4f} | "
              f"{p_sign:.4f} | {permutation_p(a, b):.3f} | {r:+.2f} |")


if __name__ == "__main__":
    main()
