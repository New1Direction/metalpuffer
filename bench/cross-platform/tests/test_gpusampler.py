"""Tests for runner/gpusampler.py with a stand-in nvidia-smi, so they run without a GPU.

Run from the repository root: python3 bench/cross-platform/tests/test_gpusampler.py
"""

from __future__ import annotations

import math
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import gpusampler  # noqa: E402

# Prints one CSV line per --loop-ms period until killed; "clocks_event_reasons.active" is unknown to it, like older
# drivers, and "power.draw" reads 400 W.
FAKE_SMI = """#!/usr/bin/env python3
import os, sys, time
args = sys.argv[1:]
query = next(a.split("=", 1)[1] for a in args if a.startswith("--query-"))
if "clocks_event_reasons.active" in query:
    print(f'Field "clocks_event_reasons.active" is not a valid field to query.', file=sys.stderr)
    sys.exit(2)
loop = next((int(a.split("=", 1)[1]) for a in args if a.startswith("--loop-ms=")), None)
values = {"timestamp": "2026/12/16 10:00:00.000", "power.draw": "400.00", "clocks.sm": "2800",
          "memory.used": "[N/A]", "clocks_throttle_reasons.active": "0x0000000000000000",
          "pid": "4242", "used_memory": "1500"}
def line():
    return ", ".join(values.get(f, "1") for f in query.split(","))
if loop is None:
    print(line())
    sys.exit(0)
time.sleep(float(os.environ.get("FAKE_SMI_DELAY_S", "0")))  # a slow start, as a real nvidia-smi has
while True:
    print(line(), flush=True)
    time.sleep(loop / 1000)
"""


class GpuSamplerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.smi = self.dir / "nvidia-smi"
        self.smi.write_text(FAKE_SMI)
        self.smi.chmod(self.smi.stat().st_mode | stat.S_IEXEC)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_an_unknown_field_is_replaced_by_its_older_name(self) -> None:
        fields = gpusampler.supported_fields(str(self.smi), ("timestamp", "power.draw", "clocks_event_reasons.active"))
        self.assertEqual(fields, ["timestamp", "power.draw", "clocks_throttle_reasons.active"])

    def test_samples_are_written_with_the_host_time_they_arrived(self) -> None:
        out = self.dir / "gpu.csv"
        before = time.time()
        with gpusampler.GpuSampler(out, ["timestamp", "power.draw", "memory.used"], interval_ms=50,
                                   nvidia_smi=str(self.smi)):
            time.sleep(0.6)
        after = time.time()
        samples = gpusampler.read_samples(out)
        self.assertGreaterEqual(len(samples), 5)
        self.assertTrue(all(before <= s["host_time"] <= after for s in samples))
        self.assertEqual(samples[0]["power.draw"], 400.0)
        self.assertIsNone(samples[0]["memory.used"])  # [N/A]
        self.assertEqual(samples[0]["timestamp"], "2026/12/16 10:00:00.000")

    def test_entering_waits_for_the_first_board_sample(self) -> None:
        # A run's energy needs a sample at or before its launch, which comes right after entering.
        out = self.dir / "gpu.csv"
        with mock.patch.dict(os.environ, {"FAKE_SMI_DELAY_S": "0.5"}):
            with gpusampler.GpuSampler(out, ["power.draw"], interval_ms=50, nvidia_smi=str(self.smi)):
                launch = time.time()
                time.sleep(0.2)
        samples = gpusampler.read_samples(out)
        self.assertTrue(samples)
        self.assertLessEqual(samples[0]["host_time"], launch)

    def test_a_sampler_that_never_samples_stops_and_says_so(self) -> None:
        with mock.patch.dict(os.environ, {"FAKE_SMI_DELAY_S": "60"}):
            started = time.time()
            with self.assertRaisesRegex(RuntimeError, "no sample"):
                with gpusampler.GpuSampler(self.dir / "gpu.csv", ["power.draw"], interval_ms=50,
                                           nvidia_smi=str(self.smi), first_sample_timeout_s=0.5):
                    pass
        self.assertLess(time.time() - started, 10.0)  # the silent nvidia-smi was stopped, not waited for

    def test_the_run_s_device_memory_is_sampled_too(self) -> None:
        apps = self.dir / "apps.csv"
        with gpusampler.GpuSampler(self.dir / "gpu.csv", ["power.draw"], interval_ms=50, nvidia_smi=str(self.smi),
                                   apps_csv=apps, apps_interval_ms=50):
            time.sleep(0.4)
        samples = gpusampler.read_samples(apps)
        self.assertGreaterEqual(len(samples), 2)
        self.assertEqual((samples[0]["pid"], samples[0]["used_memory"]), (4242.0, 1500.0))

    def test_the_sampler_stops_with_its_block(self) -> None:
        out = self.dir / "gpu.csv"
        with gpusampler.GpuSampler(out, ["power.draw"], interval_ms=20, nvidia_smi=str(self.smi)):
            time.sleep(0.2)
        size = out.stat().st_size
        time.sleep(0.2)
        self.assertEqual(out.stat().st_size, size)


class EnergyTest(unittest.TestCase):
    def samples(self, points: list[tuple[float, float]]) -> list[dict]:
        return [{"host_time": t, "power.draw": w} for t, w in points]

    def test_constant_power_integrates_to_power_times_time(self) -> None:
        got = gpusampler.energy_joules(self.samples([(t / 10, 300.0) for t in range(0, 101)]), 2.0, 7.0)
        self.assertAlmostEqual(got["joules"], 1500.0)
        self.assertAlmostEqual(got["max_gap_s"], 0.1)

    def test_the_window_edges_are_interpolated(self) -> None:
        got = gpusampler.energy_joules(self.samples([(0.0, 100.0), (1.0, 200.0), (2.0, 300.0)]), 0.5, 1.5)
        self.assertAlmostEqual(got["joules"], 200.0)  # the mean of a linear ramp from 150 W to 250 W, for 1 s

    def test_a_window_without_samples_on_both_sides_has_no_energy(self) -> None:
        got = gpusampler.energy_joules(self.samples([(1.0, 100.0), (2.0, 100.0)]), 0.5, 1.5)
        self.assertTrue(math.isnan(got["joules"]))

    def test_missing_power_readings_are_skipped(self) -> None:
        points = [{"host_time": 0.0, "power.draw": 100.0}, {"host_time": 1.0, "power.draw": None},
                  {"host_time": 2.0, "power.draw": 100.0}]
        got = gpusampler.energy_joules(points, 0.0, 2.0)
        self.assertAlmostEqual(got["joules"], 200.0)
        self.assertAlmostEqual(got["max_gap_s"], 2.0)


if __name__ == "__main__":
    unittest.main()
