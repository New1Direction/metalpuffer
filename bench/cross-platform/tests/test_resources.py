"""Tests for analysis/resources.py: what a run used, from the runner's record and the GPU sampler's files.

Run from the repository root: python3 bench/cross-platform/tests/test_resources.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis import resources  # noqa: E402
from runner import powermetrics  # noqa: E402
from test_comparisons import run  # noqa: E402

FIELDS = ["power.draw", "memory.used", "utilization.gpu", "temperature.gpu", "clocks.sm"]


def write_gpu_csv(path: Path, start: float, end: float, inside: dict, outside: dict, step: float = 0.1) -> None:
    lines = ["# utc_offset_s=0 interval_ms=100 command=nvidia-smi", "host_time," + ",".join(FIELDS)]
    t = start
    while t <= end + 1e-9:
        values = inside if 1000.0 <= t <= 1050.0 else outside
        lines.append(f"{t:.6f}," + ",".join(str(values[f]) for f in FIELDS))
        t = round(t + step, 6)
    path.write_text("\n".join(lines) + "\n")


INSIDE = {"power.draw": 400.0, "memory.used": 1500, "utilization.gpu": 90, "temperature.gpu": 70, "clocks.sm": 2800}
IDLE = {"power.draw": 30.0, "memory.used": 200, "utilization.gpu": 0, "temperature.gpu": 40, "clocks.sm": 200}


class CudaResourcesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_board_energy_memory_and_use_cover_the_run_window_only(self) -> None:
        write_gpu_csv(self.dir / "gpu.csv", 999.0, 1051.0, INSIDE, IDLE)
        r = run("pufferlib", "defaults", 101, wall=50.0)  # launched at 1000, exited at 1050, 1,000,000 steps
        got = resources.cuda_resources(r, self.dir)
        self.assertAlmostEqual(got["board_energy_j"], 400.0 * 50.0, delta=1e-6)
        self.assertAlmostEqual(got["board_j_per_m_steps"], 400.0 * 50.0)
        self.assertEqual(got["peak_device_mib"], 1500.0)
        self.assertAlmostEqual(got["mean_gpu_util"], 90.0)
        self.assertEqual(got["max_temperature_c"], 70.0)
        self.assertAlmostEqual(got["mean_sm_clock_mhz"], 2800.0)
        self.assertLessEqual(got["max_sample_gap_s"], 0.1 + 1e-6)

    def test_a_run_without_samples_over_its_whole_window_has_no_energy(self) -> None:
        write_gpu_csv(self.dir / "gpu.csv", 1001.0, 1051.0, INSIDE, IDLE)  # nothing at or before the launch
        got = resources.cuda_resources(run("pufferlib", "defaults", 101, wall=50.0), self.dir)
        self.assertIsNone(got["board_energy_j"])
        self.assertIsNone(got["board_j_per_m_steps"])

    def test_a_run_without_a_sampler_file_has_no_gpu_numbers(self) -> None:
        got = resources.cuda_resources(run("pufferlib", "defaults", 101), self.dir)
        self.assertEqual(got, {**{k: None for k in resources.CUDA_KEYS}, "note": "no gpu.csv"})


class SummaryTest(unittest.TestCase):
    def test_each_number_is_described_over_the_runs_that_have_it(self) -> None:
        per_run = [{"a": 1.0, "b": None}, {"a": 3.0, "b": 2.0}, {"a": math.nan, "b": 4.0}]
        got = resources.summarize(per_run)
        self.assertEqual((got["a"]["n"], got["a"]["missing"], got["a"]["mean"]), (2, 1, 2.0))
        self.assertEqual((got["b"]["n"], got["b"]["missing"], got["b"]["mean"]), (2, 1, 3.0))

    def test_a_number_no_run_has_is_reported_missing_not_dropped(self) -> None:
        got = resources.summarize([{"energy": None, "note": "x"}, {"energy": None}])
        self.assertEqual(got, {"energy": {"n": 0, "missing": 2}})

    def test_metal_memory_and_cpu_come_from_the_runner(self) -> None:
        r = run("metalpuffer", "defaults", 101, wall=50.0)  # 2 s of CPU in 50 s
        got = resources.metal_resources(r)
        self.assertEqual(got["peak_memory_bytes"], r.peak_memory_bytes)
        self.assertAlmostEqual(got["cpu_use"], 2.0 / 50.0)

    def test_metal_package_energy_covers_the_run_window_when_a_capture_exists(self) -> None:
        r = run("metalpuffer", "defaults", 101, wall=50.0)  # 1000 to 1050, 1,000,000 steps
        samples = [powermetrics.Sample(990.0 + 0.25 * k, 990.0 + 0.25 * (k + 1), 1.0, 9.0, 0.0, 10.0)
                   for k in range(280)]  # 990 to 1060 at 10 W
        got = resources.metal_resources(r, samples)
        self.assertAlmostEqual(got["package_energy_j"], 500.0)
        self.assertAlmostEqual(got["package_j_per_m_steps"], 500.0)
        self.assertAlmostEqual(got["mean_package_w"], 10.0)
        self.assertIsNone(resources.metal_resources(r, samples[:100])["package_energy_j"])  # ends at 1015
        self.assertNotIn("package_energy_j", resources.metal_resources(r))  # no capture: not measured at all


if __name__ == "__main__":
    unittest.main()
