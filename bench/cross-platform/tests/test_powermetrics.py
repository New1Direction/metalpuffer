"""Tests for runner/powermetrics.py: parsing powermetrics' text output, placing its samples in time, and integrating
package power over a run's window.

The sample blocks follow the text format of `powermetrics --samplers cpu_power,gpu_power` on Apple silicon. The
GPU section is copied from a real capture on the benchmark's M4 (bench/RESULTS.md, finding 0b).

Run from the repository root: python3 bench/cross-platform/tests/test_powermetrics.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import powermetrics  # noqa: E402

PREAMBLE = "Machine model: Mac16,10\nOS version: 25F80\nBoot arguments: \nBoot time: Wed Nov  4 12:02:53 2026\n\n\n\n"
ZONE = timezone(timedelta(hours=-8))


def block(end: float, elapsed_s: float, cpu_mw: int, gpu_mw: int, ane_mw: int = 0) -> str:
    stamp = datetime.fromtimestamp(math.floor(end), ZONE).strftime("%a %b %e %H:%M:%S %Y %z")
    return (f"*** Sampled system activity ({stamp}) ({elapsed_s * 1000:.2f}ms elapsed) ***\n\n\n"
            "**** Processor usage ****\n\n"
            "E-Cluster HW active frequency: 1020 MHz\n"
            f"CPU Power: {cpu_mw} mW\nGPU Power: {gpu_mw} mW\nANE Power: {ane_mw} mW\n"
            f"Combined Power (CPU + GPU + ANE): {cpu_mw + gpu_mw + ane_mw} mW\n\n"
            "**** GPU usage ****\n\n"
            "GPU HW active frequency: 1578 MHz\n"
            "GPU HW active residency:  98.20% (338 MHz:   0% 1578 MHz:  98%)\n"
            "GPU idle residency:   1.80%\n"
            f"GPU Power: {gpu_mw} mW\n\n\n")


def capture(start: float, n: int, elapsed: list[float], power_at) -> str:
    """n consecutive samples from start; elapsed cycles through the given intervals, power_at(mid) gives (cpu, gpu) mW."""
    text, t = PREAMBLE, start
    for k in range(n):
        dt = elapsed[k % len(elapsed)]
        cpu, gpu = power_at(t + dt / 2)
        text += block(t + dt, dt, cpu, gpu)
        t += dt
    return text


START = datetime(2026, 12, 16, 10, 0, 0, tzinfo=ZONE).timestamp() + 0.37  # not on a whole second
INTERVALS = [0.2501, 0.2497, 0.2503, 0.2499]  # as real captures drift around the asked interval


class ParseTest(unittest.TestCase):
    def test_each_block_gives_its_stamp_interval_and_powers(self) -> None:
        raw = powermetrics.parse(capture(START, 3, [0.25], lambda t: (1000, 9000)))
        self.assertEqual(len(raw), 3)
        self.assertEqual(raw[0]["stamp"], math.floor(START + 0.25))
        self.assertAlmostEqual(raw[0]["elapsed_s"], 0.25)
        self.assertEqual((raw[0]["cpu_w"], raw[0]["gpu_w"], raw[0]["ane_w"], raw[0]["combined_w"]),
                         (1.0, 9.0, 0.0, 10.0))

    def test_a_block_cut_off_at_the_end_of_the_file_is_dropped(self) -> None:
        text = capture(START, 3, [0.25], lambda t: (1000, 9000))
        cut = text[:text.rindex("CPU Power")]
        self.assertEqual(len(powermetrics.parse(cut)), 2)

    def test_power_averages_are_not_samples(self) -> None:
        text = capture(START, 2, [0.25], lambda t: (1000, 9000)) + "*** Power averages ***\nCPU Power: 5 mW\n"
        self.assertEqual(len(powermetrics.parse(text)), 2)


class AlignTest(unittest.TestCase):
    def test_sample_times_are_recovered_to_within_one_interval(self) -> None:
        samples, info = powermetrics.align(powermetrics.parse(capture(START, 400, INTERVALS, lambda t: (1, 1))))
        expected_end = START + sum(INTERVALS[k % 4] for k in range(400))
        self.assertLess(abs(samples[-1].end - expected_end), 0.25)
        self.assertLess(abs(samples[0].start - START), 0.25)
        self.assertLessEqual(info["offset_uncertainty_s"], 0.25)
        self.assertFalse(info["fallback"])

    def test_a_slow_drift_between_the_stamps_and_the_intervals_is_followed(self) -> None:
        # Real captures print each interval rounded to 10 microseconds; their sum drifts from the wall clock by
        # about 50 ppm (a 3,000-sample capture on the M4 drifted 10 ms). Here the printed intervals run 100 ppm
        # short of the true ones, so no single offset fits every stamp. The true intervals jitter between 100 and
        # 104 ms, as real ones do (101.7 to 109.5 ms in that capture); the jitter is what lets the stamps' rollovers
        # pin the offset.
        text, t, n = PREAMBLE, START, 6000
        for k in range(n):
            true_dt = 0.1 + 0.004 * ((k * 7919) % 10) / 10
            text += block(t + true_dt, true_dt * (1 - 1e-4), 1000, 1000)
            t += true_dt
        samples, info = powermetrics.align(powermetrics.parse(text))
        self.assertFalse(info["fallback"])
        self.assertLess(info["offset_uncertainty_s"], 0.02)
        for got, want in ((samples[0].start, START), (samples[-1].end, t)):
            self.assertLess(abs(got - want), info["offset_uncertainty_s"] + 0.005)  # the stated precision holds

    def test_samples_are_contiguous(self) -> None:
        samples, _ = powermetrics.align(powermetrics.parse(capture(START, 10, INTERVALS, lambda t: (1, 1))))
        self.assertTrue(all(abs(a.end - b.start) < 1e-9 for a, b in zip(samples, samples[1:])))


class EnergyTest(unittest.TestCase):
    def test_package_energy_over_a_run_window(self) -> None:
        launch, exit_ = START + 20.0, START + 80.0  # 10 W while the run is up, 2 W around it
        text = capture(START, 480, INTERVALS, lambda t: (1000, 9000) if launch <= t <= exit_ else (1000, 1000))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "power.txt"
            path.write_text(text)
            samples, _ = powermetrics.read(path)
        got = powermetrics.energy(samples, launch, exit_)
        self.assertAlmostEqual(got["joules"], 10.0 * 60.0, delta=2 * 0.25 * 8.0)  # an edge interval may be either
        self.assertEqual(got["scope"], "CPU + GPU + ANE package power, estimated by powermetrics")

    def test_a_window_the_capture_does_not_cover_has_no_energy(self) -> None:
        samples, _ = powermetrics.align(powermetrics.parse(capture(START, 40, [0.25], lambda t: (1, 1))))
        self.assertIsNone(powermetrics.energy(samples, START - 5.0, START + 5.0)["joules"])
        self.assertIsNone(powermetrics.energy(samples, START + 5.0, START + 50.0)["joules"])

    def test_the_capture_command_disables_power_averages(self) -> None:
        cmd = powermetrics.command(Path("/tmp/power.txt"), interval_ms=250)
        self.assertEqual(cmd[:2], ["sudo", "powermetrics"])
        self.assertIn("-a", cmd)
        self.assertEqual(cmd[cmd.index("-a") + 1], "0")
        self.assertEqual(cmd[cmd.index("--samplers") + 1], "cpu_power,gpu_power")


if __name__ == "__main__":
    unittest.main()
