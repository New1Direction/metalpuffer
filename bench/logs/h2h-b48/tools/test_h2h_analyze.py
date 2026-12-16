#!/usr/bin/env python3
"""Checks of the analysis's pooling and crossed-permutation logic on synthetic scores with known answers."""
import random
import unittest

from h2h_analyze import crossed_mean, crossed_table, pooled, spearman


class PooledTests(unittest.TestCase):
    def test_pools_both_seat_orders_from_the_first_agents_side(self):
        rows = {("a", "b", "stoch"): {"score": 0.6, "seat0_win": 0.4, "seat0_loss": 0.2, "ko_rate": 0.9},
                ("b", "a", "stoch"): {"score": 0.45, "seat0_win": 0.3, "seat0_loss": 0.4, "ko_rate": 0.95}}
        p = pooled(rows, "a", "b", "stoch")
        self.assertAlmostEqual(p["score"], 0.575)
        self.assertAlmostEqual(p["win"], 0.4)
        self.assertAlmostEqual(p["loss"], 0.25)
        self.assertAlmostEqual(p["draw"], 0.35)
        self.assertAlmostEqual(p["win"] + 0.5 * p["draw"], p["score"])
        self.assertAlmostEqual(p["timeout"], 0.075)
        self.assertAlmostEqual(p["seat0"], 0.525)

    def test_swapping_the_agents_mirrors_the_result(self):
        rows = {("a", "b", "det"): {"score": 0.7, "seat0_win": 0.5, "seat0_loss": 0.1, "ko_rate": 1.0},
                ("b", "a", "det"): {"score": 0.2, "seat0_win": 0.1, "seat0_loss": 0.7, "ko_rate": 1.0}}
        ab, ba = pooled(rows, "a", "b", "det"), pooled(rows, "b", "a", "det")
        self.assertAlmostEqual(ab["score"], 1.0 - ba["score"])
        self.assertAlmostEqual(ab["win"], ba["loss"])
        self.assertAlmostEqual(ab["seat0"], ba["seat0"])


class CrossedTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(5)
        self.n = 6
        self.F = [f"F_s{i}" for i in range(self.n)]
        self.A = [f"A0_s{i}" for i in range(self.n)]
        agents = self.F + self.A
        self.S = {}
        for i, a in enumerate(agents):
            for b in agents[i + 1:]:
                v = rng.random()
                self.S[(a, b)], self.S[(b, a)] = v, 1.0 - v
        self.V = crossed_table(self.S, self.F, self.A)

    def test_no_swaps_gives_the_mean_of_every_f_against_every_a0(self):
        want = sum(self.S[(f, a)] for f in self.F for a in self.A) / self.n ** 2
        self.assertAlmostEqual(crossed_mean(self.V, [0] * self.n), want)

    def test_swapping_every_seed_gives_one_minus_the_observed_mean(self):
        self.assertAlmostEqual(crossed_mean(self.V, [1] * self.n), 1.0 - crossed_mean(self.V, [0] * self.n))

    def test_one_swap_matches_relabelling_that_seed_by_hand(self):
        flips = [0, 1, 0, 0, 1, 0]
        F2 = [self.A[i] if f else self.F[i] for i, f in enumerate(flips)]
        A2 = [self.F[i] if f else self.A[i] for i, f in enumerate(flips)]
        want = sum(self.S[(f, a)] for f in F2 for a in A2) / self.n ** 2
        self.assertAlmostEqual(crossed_mean(self.V, flips), want)


class SpearmanTests(unittest.TestCase):
    def test_tied_values_get_their_mean_rank(self):
        # midranks 1.5, 1.5, 3 against 1, 2, 3: Pearson r = 1.5 / sqrt(1.5 * 2) = sqrt(3) / 2
        self.assertAlmostEqual(spearman([1, 1, 2], [1, 2, 3]), 3 ** 0.5 / 2)


if __name__ == "__main__":
    unittest.main()
