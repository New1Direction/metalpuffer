import copy
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import RAW, CONFIG, read
from evidence import check_clock, check_run, digest
from parity import validate
import gzip


class Audit(unittest.TestCase):
    def setUp(self):
        self.base = RAW / "development/dev2/development-H-240002"
        self.record = read(self.base / "run.json")

    def test_completed_native(self):
        expected = digest(gzip.decompress((CONFIG / "inference.gz").read_bytes()))
        self.assertEqual(
            check_run(self.record["job"], self.base, expected), (1152, True)
        )

    def test_removing_fence_invalidates(self):
        bad = copy.deepcopy(self.record)
        bad["events"] = [e for e in bad["events"] if e[0] != "G"]
        bad["cpu_fence_s"] = 0
        with self.assertRaisesRegex(ValueError, "fence"):
            check_clock(bad)

    def test_clock_shift(self):
        bad = copy.deepcopy(self.record)
        bad["checkpoints"][0]["train_s"] -= 0.001
        with self.assertRaisesRegex(ValueError, "checkpoint clock"):
            check_clock(bad)

    def test_gate_not_relaxed(self):
        original = read(RAW / "metal/stock.json")
        corrected = read(RAW / "metal/numeric1.json")
        self.assertFalse(validate(original))
        self.assertTrue(validate(corrected))
        corrected["runs"]["free"]["discrete_mismatch_steps"] = 1
        self.assertFalse(validate(corrected))

    def test_cohort(self):
        old = read(RAW / "invalidated/v1/protocol.json")
        current = read(CONFIG / "protocol.json")
        old["version"] += 1
        old["confirm_start"] += old["confirm_count"]
        self.assertEqual(old, current)
        self.assertFalse(read(RAW / "invalidated/v1/invalidated.json")["eligible"])


if __name__ == "__main__":
    unittest.main()
