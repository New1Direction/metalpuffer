"""A resume can continue only the unstarted suffix of an offline study."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.common import Invalid, atomic, read, seal, sha
from tools.metalswarm.cpu_study import wait_for_idle
from tools.metalswarm.diagnostic_pause import HOLD, Suspended, boundary, request
from tools.metalswarm.legacy_replay import readiness
from tools.metalswarm.score_resume import interrupt, load, previous


class Paused(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name).resolve()
        self.plan = dict(
            eligible=False,
            profile=False,
            order=[
                dict(seed=s, first=first, games="record") for s, first in [(81, "queue"), (82, "packed")]
            ],
        )
        seal(self.out / "plan.json", self.plan)
        self.reason = "Suspended: " + HOLD

    def test_no_sampling_during_pause(self):
        first = request(self.out)
        self.assertFalse(first["acknowledged"])
        self.assertEqual(request(self.out), first)
        with patch("tools.metalswarm.cpu_study.sample") as collect:
            with self.assertRaises(Suspended):
                wait_for_idle(self.out, float("inf"), [], pausable=True)
            collect.assert_not_called()
        with patch("tools.metalswarm.legacy_replay.sample") as collect:
            with self.assertRaises(Suspended):
                readiness(self.out, float("inf"))
            collect.assert_not_called()
        self.assertTrue(request(self.out)["acknowledged"])
        self.assertEqual(request(self.out, clear=True)["state"], "cleared")
        boundary(self.out)
        self.assertFalse(request(self.out)["acknowledged"])

    def test_untrusted_marker(self):
        request(self.out)
        atomic(self.out / "plan.json", self.plan | dict(extra=1), mode=0o400)
        with self.assertRaisesRegex(Invalid, "drift"):
            boundary(self.out)
        with self.assertRaises(Invalid):
            request(self.out, clear=True)

    def partial(self):
        seed = self.out / "81"
        seal(seed / "queue.json", dict(seed=81))
        seal(seed / "queue-result.json", dict(archive_eval_ns=2500000))
        seal(seed / "queue.csv.gz", b"unit-test-only")
        row = dict(arm="queue", ms=2.5, games="record")
        quiet = dict(
            thermal="nominal", disk_gb=8, available_mb=4096, swapout_delta=0, cpu=8, gpu=1, gpu_before=1
        )
        sensors = [quiet, quiet, quiet | dict(step="queue", seed=81)]
        interrupt(self.out, self.plan, [], [row], sensors, self.reason)
        return row, sensors

    def test_partial_chain(self):
        interrupt(self.out, self.plan, [], [], [], self.reason)
        row, sensors = self.partial()
        reports, pending, saved, tail = load(self.out, self.plan)
        self.assertEqual((reports, pending, saved), ([], [row], sensors))
        files = sorted((self.out / "handoffs").glob("*.json"))
        self.assertEqual(sha(files[1]), tail)
        self.assertEqual(read(files[1])["parent"], sha(files[0]))
        seal(self.out / "resources.json", sensors)
        previous(self.out, self.plan, complete=dict(rows=[], handoff=tail))
        with self.assertRaisesRegex(Invalid, "checkpoint chain"):
            previous(self.out, self.plan, complete=dict(rows=[], handoff=None))
        with self.assertRaisesRegex(Invalid, "terminal"):
            load(self.out, self.plan)

    def test_no_retakes(self):
        self.partial()
        seal(self.out / "81/packed.json", dict(seed=81))
        with self.assertRaisesRegex(Invalid, "unacknowledged"):
            load(self.out, self.plan)

    def test_no_changed_or_missing_output(self):
        self.partial()
        target = self.out / "81/queue.csv.gz"
        atomic(target, b"changed")
        with self.assertRaisesRegex(Invalid, "changed CPU"):
            load(self.out, self.plan)
        target.unlink()
        with self.assertRaisesRegex(Invalid, "vanished"):
            load(self.out, self.plan)

    def test_failure_is_terminal(self):
        with self.assertRaisesRegex(Invalid, "unrecognized"):
            interrupt(self.out, self.plan, [], [], [], "Invalid: parity")
        with self.assertRaisesRegex(Invalid, "no pausable"):
            load(self.out, self.plan)
