"""Negative controls for the walking score. No training or GPU work."""

import csv
from pathlib import Path
import unittest

from check_walk import classify, read_output


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        # Use a raw numeric row, before read_output adds the outcome label.
        self.text = Path("results/dev-cpu-100.csv").read_text()
        first = next(csv.DictReader(self.text.splitlines()))
        self.row = {key: float(value) for key, value in first.items()}

    def test_rejected(self):
        for changes, expected in (
                (dict(ticks=999), "incomplete"),
                (dict(failure=1), "height"),
                (dict(failure=2), "tilt"),
                (dict(failure=3), "nonfoot"),
                (dict(failure=4), "invalid"),
                (dict(x=float("nan")), "invalid"),
                (dict(x=0.), "progress"),
                (dict(x=7.99), "progress"),
                (dict(q4=1.19), "progress"),
                (dict(landings=19, left=10, right=9), "landings"),
                (dict(landings=0, left=0, right=0), "landings"),
                (dict(support=899), "support"),
                (dict(min_up=.706), "incomplete"),
                (dict(min_z=.59), "incomplete")):
            with self.subTest(changes=changes):
                self.assertEqual(classify(self.row | changes), expected)

    def test_equal_to_threshold(self):
        r = dict(self.row, ticks=1000, support=900, x=8., landings=20, left=10, right=10,
                 q1=1.2, q2=2.4, q3=2.4, q4=2.0)
        self.assertEqual(classify(r), "walk")

    def test_incomplete_or_duplicate_trials(self):
        lines = self.text.splitlines()
        for bad in (lines[:-1], lines[:-1]+[lines[-2]]):
            with self.assertRaises(ValueError):
                read_output("\n".join(bad), [8801], 20)


if __name__ == "__main__":
    unittest.main()
