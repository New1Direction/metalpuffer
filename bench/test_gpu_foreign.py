#!/usr/bin/env python3
"""Tests for bench/gpu_foreign.py, the monitor that decides whether a benchmark run had the GPU to itself.

Run from the repo root:  python3 -m unittest bench/test_gpu_foreign.py -v
No GPU needed: a fake `ioreg` on PATH prints a canned client list, and the real `snap` and `diff` commands run on it.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MONITOR = Path(__file__).resolve().parent / "gpu_foreign.py"
SECOND_NS = 1_000_000_000

# One Metal client: (registry id, creator as ioreg prints it, accumulatedGPUTime of each AppUsage entry in ns).
Client = tuple[str, str, tuple[int, ...]]


def ioreg_text(clients: list[Client]) -> str:
    """`ioreg -r -c AGXDeviceUserClient -l -w0` output for these clients, in ioreg's layout: the header, then the
    client's AppUsage line, then its IOUserClientCreator line."""
    blocks = []
    for client_id, creator, times in clients:
        usage = ",".join(f'{{"API"="Metal","lastSubmittedTime"=1,"accumulatedGPUTime"={t}}}' for t in times)
        blocks.append(
            f"+-o AGXDeviceUserClient  <class AGXDeviceUserClient, id {client_id}, !registered, !matched, active, "
            "busy 0, retain 5>\n"
            "    {\n"
            f'      "AppUsage" = ({usage})\n'
            f'      "IOUserClientCreator" = "{creator}"\n'
            "    }\n"
            "    \n"
        )
    return "\n".join(blocks)


WINDOW_SERVER = ("0x100000de1", "pid 422, WindowServer", (150 * SECOND_NS, 2 * SECOND_NS))
IDLE = ("0x100000fd1", "pid 673, AccessibilityUIS", ())


class ForeignShare(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        fake = self.dir / "ioreg"
        fake.write_text('#!/bin/sh\ncat "$FAKE_IOREG_OUTPUT"\n')
        fake.chmod(0o755)

    def monitor(self, *args: str, ioreg_output: str = "") -> str:
        out_file = self.dir / "ioreg.txt"
        out_file.write_text(ioreg_output)
        env = dict(os.environ, PATH=f"{self.dir}{os.pathsep}{os.environ['PATH']}", FAKE_IOREG_OUTPUT=str(out_file))
        proc = subprocess.run([sys.executable, str(MONITOR), *args], env=env, capture_output=True, text=True,
                              timeout=30, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def foreign(self, before: list[Client], after: list[Client]) -> tuple[float, set[str]]:
        """Other processes' GPU share (%) over an interval that starts and ends with these clients, and the
        processes the monitor names for it."""
        self.monitor("snap", str(self.dir / "a.json"), ioreg_output=ioreg_text(before))
        self.monitor("snap", str(self.dir / "b.json"), ioreg_output=ioreg_text(after))
        share, top = self.monitor("diff", str(self.dir / "a.json"), str(self.dir / "b.json")).split(" ", 1)
        names = set() if top == "-" else {entry.split("=", 1)[0] for entry in top.split(",")}
        return float(share), names

    def test_gpu_time_goes_to_the_client_that_used_it(self):
        finder_before = ("0x10000102a", "pid 667, Finder", (2 * SECOND_NS,))
        finder_after = ("0x10000102a", "pid 667, Finder", (3 * SECOND_NS,))
        share, names = self.foreign([WINDOW_SERVER, IDLE, finder_before], [WINDOW_SERVER, IDLE, finder_after])
        self.assertGreater(share, 0.0)
        self.assertEqual(names, {"Finder"})

    def test_client_opened_during_the_interval_counts_in_full(self):
        new_app = ("0x100099001", "pid 92890, Groundleap", (SECOND_NS,))
        share, names = self.foreign([WINDOW_SERVER, IDLE], [WINDOW_SERVER, IDLE, new_app])
        self.assertGreater(share, 0.0)
        self.assertEqual(names, {"Groundleap"})

    def test_metalpuffer_own_time_is_not_foreign(self):
        finder = ("0x10000102a", "pid 667, Finder", (2 * SECOND_NS,))
        run_before = ("0x100099002", "pid 91000, metalpuffer", (SECOND_NS,))
        run_after = ("0x100099002", "pid 91000, metalpuffer", (5 * SECOND_NS,))
        share, names = self.foreign([WINDOW_SERVER, finder, run_before], [WINDOW_SERVER, finder, run_after])
        self.assertEqual((share, names), (0.0, set()))


if __name__ == "__main__":
    unittest.main()
