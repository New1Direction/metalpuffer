import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import RAW, read
from canonical import audit, compare, CANONICAL


class CanonicalReference(unittest.TestCase):
    def test_metal_reference(self):
        self.assertTrue(audit("metal", RAW / "metal")["pass"])

    def test_different_host_oracle(self):
        d = read(CANONICAL)
        d["runs"]["free"]["ref_float"] = "0" * 32
        verdict = compare(d, read(CANONICAL))
        self.assertTrue(verdict["local_pass"])
        self.assertFalse(verdict["canonical_pass"])
        self.assertIn("free", verdict["reference_differences"])

    def test_local_failure(self):
        result = compare(read(RAW / "metal/stock.json"), read(CANONICAL))
        self.assertEqual(result["reference_differences"], {})
        self.assertFalse(result["canonical_pass"])
