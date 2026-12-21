import gzip
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from independent_check import km
from legacy_eval import games, COLUMNS
from static_chunks import cyclic
from host_scores import summarize
from fractions import Fraction


class Replication(unittest.TestCase):
    def test_censoring_and_ties(self):
        estimates, curve = km([(1, True), (1, False), (2, True), (3, False)])
        self.assertEqual(curve[0], (1, Fraction(3, 4), 4, 1))
        self.assertEqual(curve[1], (2, Fraction(3, 8), 2, 1))
        self.assertEqual(estimates["median"], 2)
        self.assertIsNone(km([(0, False), (1, False)])[0]["median"])

    def test_changed_cpu_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected CPU worker"):
            cyclic("different worker assignment")

    def test_invalid_frame_offset(self):
        with tempfile.TemporaryDirectory() as d:
            file = pathlib.Path(d) / "bad.csv.gz"
            text = ",".join(COLUMNS) + "\n0,0,0,3,400,1197,0,400,aaaa\n"
            file.write_bytes(gzip.compress(text.encode()))
            with self.assertRaisesRegex(ValueError, "game limits"):
                games(file, True)

    def test_preserve_truncated_score(self):
        stats = summarize([(0, 0, 123, 108000, 36000, 1), (1, 0, 1, 303, 101, 0)], 2)
        self.assertEqual(stats["score"], 62)
        self.assertEqual(stats["truncated"], 1)
        self.assertAlmostEqual(stats["score_sd"], (2 * 61**2) ** 0.5)
