"""Tests for running and measuring one benchmark process (runner/procs.py).

Run from the repository root: python3 bench/cross-platform/tests/test_procs.py
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import procs  # noqa: E402

PY = sys.executable


class LinuxSwapTest(unittest.TestCase):
    MEMINFO = "MemTotal:       65536000 kB\nSwapCached:            0 kB\nSwapTotal:       8388604 kB\nSwapFree:        8000000 kB\n"

    def test_swap_in_use_is_total_minus_free_in_bytes(self) -> None:
        self.assertEqual(procs.parse_meminfo_swap_used(self.MEMINFO), (8388604 - 8000000) * 1024)

    def test_a_machine_without_swap_uses_none(self) -> None:
        self.assertEqual(procs.parse_meminfo_swap_used("SwapTotal: 0 kB\nSwapFree: 0 kB\n"), 0)

    def test_meminfo_without_swap_lines_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            procs.parse_meminfo_swap_used("MemTotal: 1 kB\n")

    def test_the_platform_reader_matches_the_platform(self) -> None:
        expected = procs.macos_swap_used if sys.platform == "darwin" else procs.linux_swap_used
        self.assertIs(procs.swap_reader(), expected)


class RunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.log = self.dir / "out.log"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_a_process_that_ends_by_itself_is_measured_from_the_outside(self) -> None:
        before = time.time()
        rec = procs.run([PY, "-c", "import time; x = bytearray(64 << 20); time.sleep(0.2)"], self.dir, self.log, 30)
        self.assertEqual(rec.returncode, 0)
        self.assertIsNone(rec.killed_reason)
        self.assertFalse(rec.timed_out)
        self.assertGreaterEqual(rec.wall_s, 0.2)
        self.assertLessEqual(before, rec.launch_wall)
        self.assertLess(rec.launch_wall, rec.exit_wall)
        self.assertGreater(rec.max_rss_bytes, 64 << 20)

    @unittest.skipUnless(sys.platform == "darwin", "the footprint comes from macOS's proc_pid_rusage")
    def test_the_peak_footprint_counts_the_memory_a_process_touched(self) -> None:
        code = "b = bytearray(300 << 20); b[::4096] = b'x' * len(b[::4096]); del b; c = bytearray(8)"
        rec = procs.run([PY, "-c", code], self.dir, self.log, 30)
        self.assertGreaterEqual(rec.peak_footprint_bytes, 300 << 20)  # a peak: the memory was freed before exit

    @unittest.skipUnless(sys.platform == "darwin", "the footprint comes from macOS's proc_pid_rusage")
    def test_a_killed_process_still_has_its_peak_footprint(self) -> None:
        code = "import time; b = bytearray(200 << 20); b[::4096] = b'x' * len(b[::4096]); time.sleep(30)"
        rec = procs.run([PY, "-c", code], self.dir, self.log, 2.0)
        self.assertEqual(rec.killed_reason, "wall limit")
        self.assertGreaterEqual(rec.peak_footprint_bytes, 200 << 20)

    def test_the_exit_status_and_both_output_streams_are_kept(self) -> None:
        code = "import sys; print('to stdout'); print('to stderr', file=sys.stderr); sys.exit(3)"
        rec = procs.run([PY, "-c", code], self.dir, self.log, 30)
        self.assertEqual(rec.returncode, 3)
        text = self.log.read_text()
        self.assertIn("to stdout", text)
        self.assertIn("to stderr", text)

    def test_a_process_over_its_wall_limit_is_killed_and_flagged(self) -> None:
        rec = procs.run([PY, "-c", "import time; time.sleep(30)"], self.dir, self.log, 0.3)
        self.assertTrue(rec.timed_out)
        self.assertEqual(rec.killed_reason, "wall limit")
        self.assertNotEqual(rec.returncode, 0)
        self.assertLess(rec.wall_s, 5)

    def test_a_guard_that_objects_stops_the_process_with_its_reason(self) -> None:
        calls = []

        def guard() -> str | None:
            calls.append(1)
            return "swap grew" if len(calls) >= 3 else None

        rec = procs.run([PY, "-c", "import time; time.sleep(30)"], self.dir, self.log, 60, guard=guard,
                        guard_interval_s=0.05)
        self.assertEqual(rec.killed_reason, "swap grew")
        self.assertFalse(rec.timed_out)
        self.assertGreaterEqual(len(calls), 3)
        self.assertLess(rec.wall_s, 5)

    def test_a_quiet_guard_changes_nothing(self) -> None:
        rec = procs.run([PY, "-c", "pass"], self.dir, self.log, 30, guard=lambda: None, guard_interval_s=0.01)
        self.assertEqual(rec.returncode, 0)
        self.assertIsNone(rec.killed_reason)


class GuardTest(unittest.TestCase):
    def test_swap_usage_is_read_from_sysctl_output(self) -> None:
        sample = "total = 3072.00M  used = 1536.25M  free = 1535.75M  (encrypted)"
        self.assertEqual(procs.parse_swap_used(sample), int(1536.25 * 1024 * 1024))
        self.assertEqual(procs.parse_swap_used("total = 0.00M  used = 0.00M  free = 0.00M"), 0)
        self.assertEqual(procs.parse_swap_used("total = 2.00G  used = 1.50G  free = 0.50G"), int(1.5 * (1 << 30)))
        with self.assertRaises(ValueError):
            procs.parse_swap_used("nonsense")

    def test_the_memory_guard_objects_to_swap_growth_and_a_full_disk(self) -> None:
        readings = iter([100, 100 + (3 << 30)])
        guard = procs.memory_guard(max_swap_growth=2 << 30, min_free_disk=1 << 30, disk=Path("."),
                                   swap_used=lambda: next(readings), free_disk=lambda: 10 << 30)
        reason = guard()
        self.assertIsNotNone(reason)
        self.assertIn("swap", reason or "")
        guard = procs.memory_guard(max_swap_growth=2 << 30, min_free_disk=1 << 30, disk=Path("."),
                                   swap_used=lambda: 0, free_disk=lambda: 1 << 20)
        self.assertIn("disk", guard() or "")
        guard = procs.memory_guard(max_swap_growth=2 << 30, min_free_disk=1 << 30, disk=Path("."),
                                   swap_used=lambda: 0, free_disk=lambda: 10 << 30)
        self.assertIsNone(guard())


if __name__ == "__main__":
    unittest.main()
