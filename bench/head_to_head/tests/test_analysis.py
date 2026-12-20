import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import analysis_stats as s
from session import choose, stats
from design import P, schedule
from power import integrate
from common import RAW
from collections import Counter


class Analysis(unittest.TestCase):
    def test_km_ties_and_unreached(self):
        for pairs in (
            [(1, 1), (1, 0), (2, 1), (3, 0)],
            [(0, 0), (2, 0), (2, 0)],
            [(0, 0), (1, 1), (2, 0)],
            [(1, 1), (1, 1), (1, 0), (1, 0)],
        ):
            self.assertEqual(s.quick_km(pairs), stats.km_median(*zip(*pairs))["median"])
        self.assertIsNone(s.km_ratio([(1, 0)], [(1, 1)])["ratio"])

    def test_balance(self):
        for backend, winner in (("metal", "prior"), ("cuda", "default")):
            confirm = schedule(backend, "confirm", winner)
            orders = Counter(
                "".join(x["arm"] for x in confirm[i : i + 3]) for i in range(0, 90, 3)
            )
            self.assertEqual(len(orders), 6)
            self.assertEqual(set(orders.values()), {5})
            for j in confirm:
                self.assertEqual(
                    j["steps"], 54_919_168 if j["arm"] == "H" else 99_876_864
                )
            groups = [
                set(j["seed"] for j in schedule(backend, phase, winner))
                for phase in ("development", "smoke", "tuning", "confirm", "thermal")
            ]
            self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_selection(self):
        self.assertEqual(choose("metal", RAW / "invalidated/v1")["winner"], "prior")

    def test_energy_boundaries(self):
        rows = [(0, 10), (100000000, 20), (200000000, 30)]
        self.assertAlmostEqual(integrate(rows, [(50000000, 150000000)])["J"], 2.0)
        self.assertIsNone(integrate(rows, [(-1, 1)]))
        self.assertIsNone(integrate([(0, 10), (600000000, 20)], [(0, 10)]))

    def test_censor(self):
        r = {
            "checkpoints": [{"score": 100, "train_s": 1}, {"score": 699, "train_s": 2}]
        }
        self.assertEqual(s.crossing(r), (2, 0))
        self.assertEqual(s.crossing(r, 100), (1, 1))
        self.assertEqual(s.crossing({"checkpoints": []}), (0, 0))

    def test_direction_and_margin(self):
        self.assertEqual(P["bootstrap_count"], 20000)
        self.assertEqual(s.rate_ratio([2, 4], [1, 2])["ci"], [2, 2])
        self.assertTrue(s.noninferiority([800, 800], [800, 800])["mutual"])
        self.assertFalse(s.noninferiority([784, 784], [800, 800])["metal"]["passes"])
        self.assertEqual(s.km_ratio([(1, 1), (2, 1)], [(2, 1), (4, 1)])["ratio"], 2)


if __name__ == "__main__":
    unittest.main()
