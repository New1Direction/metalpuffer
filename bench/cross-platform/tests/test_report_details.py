"""Checks the additional descriptive rows for RESULTS.md without a GPU or raw sessions."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import report_details as details  # noqa: E402
from analysis.runs import Checkpoint  # noqa: E402
from runner.powermetrics import Sample  # noqa: E402
from test_comparisons import run  # noqa: E402


def cuda_run():
    base = run("pufferlib", "defaults", 101, wall=2.0)
    return replace(base, times_lost=True, checkpoints=(Checkpoint(500_000, 1000.0, False, 50.0),
                                                       Checkpoint(1_000_000, 1001.0, True, 70.0)))


def board(end=1002.0):
    return [{"host_time": t, "power.draw": 100.0} for t in (999.9, 1000.25, end)]


class DetailsTest(unittest.TestCase):
    def test_reconstructed_energy_uses_both_launch_bounds_at_the_first_crossing(self):
        energy = details.to_target(cuda_run(), board(), 50)
        self.assertEqual(energy, {"reached": 1, "board_lower_j": 50.0, "board_upper_j": 150.0})

    def test_no_extrapolation_or_imputing_an_energy_for_a_miss(self):
        self.assertEqual(details.to_target(cuda_run(), board(1001.0), 50),
                         {"reached": 1, "board_lower_j": 50.0, "board_upper_j": None})
        self.assertEqual(details.to_target(cuda_run(), board(), 100),
                         {"reached": 0, "board_lower_j": None, "board_upper_j": None})

    def test_measured_checkpoint_time_gives_one_integral_even_on_cuda(self):
        measured = replace(cuda_run(), times_lost=False, checkpoints=(Checkpoint(500_000, 1001.25, False, 50.0),))
        self.assertEqual(details.to_target(measured, board(), 50), {"reached": 1, "board_j": 125.0})

    def test_metal_uses_the_package_and_file_time_including_startup(self):
        metal = run("metalpuffer", "tuned", 101, crossing=3.0)
        samples = [Sample(999.0, 1001.0, None, None, None, 10.0), Sample(1001.0, 1004.0, None, None, None, 20.0)]
        self.assertEqual(details.to_target(metal, samples, 100), {"reached": 1, "package_j": 50.0})
        self.assertIsNone(details.to_target(metal, samples[:1], 100)["package_j"])

    def test_process_peak_excludes_outside_samples_and_is_not_whole_board_memory(self):
        r = replace(cuda_run(), max_rss_bytes=10 * 2**20)
        samples = [{"host_time": t, "pid": 1, "used_memory": mib}
                   for t, mib in ((999.0, 200.0), (1001.0, 21.0), (1001.5, 20.0))]
        self.assertEqual(details.process_memory(r, samples),
                         {"host_mib": 10.0, "process_device_mib": 21.0, "sum_mib": 31.0, "samples": 2})
        self.assertIsNone(details.process_memory(r, [])["sum_mib"])
        self.assertIsNone(details.process_memory(r, [*samples, dict(samples[1], pid=2)])["process_device_mib"])

    def test_clock_summary_counts_distinct_pairs_and_preserves_apparent_prelaunch(self):
        r = cuda_run()
        r = replace(r, log_points=(*r.log_points, r.log_points[-1]), launch_wall=1000.1)
        data = details.clock(r)
        self.assertEqual(data["distinct_points"], 2)
        self.assertAlmostEqual(data["first_fraction"], 0.1)
        self.assertEqual(data["prelaunch"], 1)
        self.assertEqual(data["before_over_after"], 1.0)


if __name__ == "__main__":
    unittest.main()
