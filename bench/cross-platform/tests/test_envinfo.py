"""Tests for runner/envinfo.py: a session records what the machine is, never which machine it is. Serial numbers,
hardware and GPU UUIDs and the host name identify one machine, and a session's records may be shared.

Run from the repository root: python3 bench/cross-platform/tests/test_envinfo.py
"""
from __future__ import annotations

import platform
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner import envinfo  # noqa: E402

SYSTEM_PROFILER = """Hardware:

    Hardware Overview:

      Model Name: Mac mini
      Chip: Apple M4
      Total Number of Cores: 10 (4 Performance and 6 Efficiency)
      Memory: 16 GB
      Serial Number (system): XXXX0000XXXX
      Hardware UUID: 00000000-0000-0000-0000-000000000000
      Provisioning UDID: 00000000-0000000000000000"""
NVIDIA_SMI_Q = """==============NVSMI LOG==============
Attached GPUs                             : 1
GPU 00000000:01:00.0
    Product Name                          : NVIDIA GeForce RTX 5090
    Serial Number                         : 0000000000000
    GPU UUID                              : GPU-00000000-0000-0000-0000-000000000000
    Driver Version                        : 580.00"""


class RedactionTest(unittest.TestCase):
    def test_the_mac_hardware_report_keeps_what_the_machine_is_and_drops_which_one_it_is(self) -> None:
        kept = envinfo.redacted(SYSTEM_PROFILER)
        for line in ("Model Name: Mac mini", "Chip: Apple M4", "Total Number of Cores: 10", "Memory: 16 GB"):
            self.assertIn(line, kept)
        for word in ("Serial Number", "Hardware UUID", "Provisioning UDID"):
            self.assertNotIn(word, kept)

    def test_the_gpu_report_keeps_the_model_and_driver_and_drops_the_serial_number_and_uuid(self) -> None:
        kept = envinfo.redacted(NVIDIA_SMI_Q)
        self.assertIn("NVIDIA GeForce RTX 5090", kept)
        self.assertIn("580.00", kept)
        self.assertNotIn("Serial Number", kept)
        self.assertNotIn("GPU-00000000", kept)

    def test_the_kernel_record_has_no_host_name(self) -> None:
        uname = envinfo.common()["uname"]
        self.assertEqual(uname["cmd"], ["uname", "-srvm"])
        host = platform.node().split(".")[0]
        if host:  # a failure must not print the record: test output may be shared
            self.assertFalse(host in uname["stdout"], "the host name is in the kernel record")

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_this_macs_record_has_no_serial_number_or_uuid(self) -> None:
        hardware = envinfo.macos()["hardware"]["stdout"]
        self.assertIn("Chip:", hardware)
        for word in ("Serial Number", "Hardware UUID", "Provisioning UDID"):
            self.assertFalse(word in hardware, f"{word} is in the hardware record")

    @unittest.skipUnless(sys.platform == "darwin", "macOS only")
    def test_the_process_list_names_each_program_without_its_path(self) -> None:
        processes = envinfo.macos()["gpu_processes_hint"]  # a path can show the owner's home directory
        self.assertIn("launchd", processes["stdout"])
        self.assertFalse("/" in processes["stdout"], "a path is in the process list")


if __name__ == "__main__":
    unittest.main()
