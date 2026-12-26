"""Resource windows and the read-only preflight command. No live hardware probes."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.common import Invalid, lock
from tools.metalswarm.monitor import problems
from tools.metalswarm.readiness import check_window, split_windows, totals


def observation(t, **values):
    out = dict(
        at=t, thermal="nominal", cpu=8, gpu=5, gpu_before=1, disk_gb=9, available_mb=5600, swapout_delta=0
    )
    out.update(values)
    if "step" not in out:
        out["issues"] = problems(out, timing=True)
    return out


class TimingGates(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("MACHINE", "MEASURING", "BUILDER"):
            self.enterContext(patch("tools.metalswarm.readiness." + name, self.root / name))

    def test_occupied_locks_prevent_sampling(self):
        with patch("tools.metalswarm.readiness.sample") as sample:
            for name in ("MACHINE", "MEASURING", "BUILDER"):
                with lock(self.root / name):
                    r = check_window(self.root)
                    self.assertFalse(r["quiet"])
                    self.assertIn(name, r["issues"][0])
            sample.assert_not_called()

    def test_release_locks_and_no_retry_by_default(self):
        for pair, expected in [
            ([observation(1), observation(2)], True),
            ([observation(1), observation(2, gpu_before=11)], False),
            ([observation(1, cpu=None)], False),
        ]:
            with patch("tools.metalswarm.readiness.sample", side_effect=pair):
                value = check_window(self.root / "absent")
                self.assertEqual(value["quiet"], expected)
                self.assertEqual(value["attempts"], 1)
            with lock(self.root / "MACHINE"), lock(self.root / "MEASURING"), lock(self.root / "BUILDER"):
                self.assertFalse((self.root / "absent").exists())
        for wait in (-1, True, 0.1, 3601):
            with self.assertRaises(Invalid):
                check_window(self.root, wait=wait)

    def test_requires_a_fresh_pair_after_retry(self):
        with (
            patch(
                "tools.metalswarm.readiness.sample",
                side_effect=[observation(1), observation(2, cpu=31), observation(3), observation(4)],
            ) as sample,
            patch("tools.metalswarm.readiness.time.sleep"),
        ):
            r = check_window(self.root, wait=10)
            self.assertTrue(r["quiet"])
            self.assertEqual(sample.call_count, 4)
            self.assertEqual(r["blocked_attempts"], {"cpu": 1})

    def test_invalid_numbers_fail_closed(self):
        for name in ("cpu", "gpu", "gpu_before", "disk_gb", "available_mb", "swapout_delta"):
            for value in (None, False, -1, float("nan"), float("inf")):
                self.assertTrue(problems(observation(1, **{name: value}), timing=True))

    def test_window_reconstruction_counts_blocked_samples_and_preserves_warnings(self):
        launch = dict(index=1, series="width", seed=97, arm="width8", clock_ns=351000000)
        samples = [
            observation(1, cpu=33),
            observation(2, gpu=18),
            observation(5, cpu=None, gpu=19),
            observation(6),
            observation(7),
            observation(8, step="width8", seed=97, cpu=32),
        ]
        rows = split_windows(samples, [launch])
        result = totals(rows, samples)
        self.assertEqual(result["clocks"], 1)
        self.assertEqual(result["post_warning"], 1)
        self.assertEqual(result["blocked"], 3)
        self.assertEqual(result["blocked_both"], 1)
        self.assertEqual(result["missing_occupancy"], 1)
        self.assertEqual(result["longest_preflight_span_s"], 6)
        for changed in (
            samples[:4] + samples[-1:],
            samples[:-1] + [samples[-1] | dict(seed=1)],
            samples + [observation(9)],
            samples[:-1],
            [samples[0] | dict(issues=[])] + samples[1:],
        ):
            with self.assertRaises(Invalid):
                split_windows(changed, [launch])
