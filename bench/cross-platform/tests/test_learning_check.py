"""Tests for the learning-quality check's job list (optimization/learning_check.py).

Run from the repository root: python3 bench/cross-platform/tests/test_learning_check.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimization import learning_check  # noqa: E402
from optimization.run_profile import TUNED_PATH  # noqa: E402
from runner import jobs  # noqa: E402

TRACKS = jobs.load_tracks()
TUNED = json.loads(TUNED_PATH.read_text())


class CheckJobsTest(unittest.TestCase):
    def test_the_check_reruns_the_tuned_arm_s_confirmatory_jobs_in_seed_order(self):
        found = learning_check.check_jobs(TRACKS, TUNED, 101, 130)
        self.assertEqual([j.seed for j in found], list(range(101, 131)))
        self.assertTrue(all(j.kind == "tuned" for j in found))
        confirmatory = {j.job_id: j for j in jobs.confirmatory_jobs(TRACKS, "metalpuffer", TUNED)}
        self.assertTrue(all(confirmatory[j.job_id] == j for j in found))

    def test_seeds_outside_the_confirmatory_range_are_refused(self):
        with self.assertRaisesRegex(ValueError, "not all confirmatory seeds"):
            learning_check.check_jobs(TRACKS, TUNED, 101, 131)

    def test_a_reversed_range_is_refused(self):
        with self.assertRaisesRegex(ValueError, "comes after"):
            learning_check.check_jobs(TRACKS, TUNED, 110, 101)


if __name__ == "__main__":
    unittest.main()
