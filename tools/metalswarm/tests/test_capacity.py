import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.capacity import (
    MAX_RESERVE,
    SLOTS,
    arrive,
    forecast,
    reassess,
    service,
)
from tools.metalswarm.common import DAY, Invalid
from tools.metalswarm.store import Journal


class CapacityTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.j = Journal(Path(td.name).resolve(), create=True)
        self.addCleanup(self.j.close)

    def test_real_arrival_survives_reentry(self):
        j = self.j
        j.plan("entry", [dict(arm="trial", seed=11, revision="test")])
        arrive(j, 1)
        t = j.get("arrival:1")
        arrive(j, 1)
        self.assertEqual(t, j.get("arrival:1"))
        self.assertEqual(service(j, groups=("entry",)), [])
        j.begin(1)
        j.finish(1, evidence={"test": True})
        points = service(j, groups=("entry",))
        self.assertEqual(len(points), 1)
        self.assertGreater(points[0][2], 0)
        j.set("arrival:1", time.time() + 1)
        with self.assertRaisesRegex(Invalid, "nonmonotone"):
            service(j, groups=("entry",))

    def test_sustained_busy_host_cap_keeps_all_slots(self):
        base = 4 * 3600
        quiet = forecast([(i, 2, 15) for i in range(40)], base)
        busy = forecast([(i, 190, 15) for i in range(40)], base)
        saturated = forecast([(i, 440, 15) for i in range(40)], base)
        self.assertEqual(SLOTS, 220)
        self.assertEqual(quiet["reserve_s"], base)
        self.assertAlmostEqual(busy["reserve_s"], 1.2 * 220 * 205 + 3600)
        self.assertFalse(busy["at_risk"])
        self.assertEqual(saturated["reserve_s"], MAX_RESERVE)
        self.assertTrue(saturated["at_risk"])
        self.assertEqual(saturated["validation_slots"], 220)

    def test_deadline_never_moves_freeze_only_advances(self):
        j = self.j
        start = time.time() - 3000
        deadline = start + DAY
        j.set("start", start)
        j.set("deadline", deadline)
        j.set("pilot_passed", dict(reserve_s=14400))
        j.set("freeze_by", deadline - 14400)
        j.plan("development", [dict(arm="test", seed=i, revision="fixture") for i in range(50)])
        with self.assertRaisesRegex(sqlite3.IntegrityError, "launch is immutable"):
            j.db.execute("UPDATE launches SET state='verified' WHERE id=1")
        for i in range(1, 51):
            # Artificial times in a throwaway scheduling test. No model, policy, or benchmark.
            begin = start + i * 230 if i <= 10 else start + 2300 + (i - 10) * 16
            j.set(f"arrival:{i}", begin - (200 if i <= 10 else 1))
            # Use the production reservation and settlement transitions. Direct
            # planned -> verified writes must fail even in a disposable journal.
            with patch("tools.metalswarm.store.time.time", return_value=begin):
                j.begin(i)
            with patch("tools.metalswarm.store.time.time", return_value=begin + 14):
                j.finish(i, evidence={"fixture": True})
            if i == 9:
                reassess(j)
                self.assertIsNone(j.get("capacity"))
            if i == 10:
                reassess(j)
                advanced = j.get("freeze_by")
                self.assertLess(advanced, deadline - 14400)
        reassess(j)
        self.assertEqual(j.get("capacity")["mean_wait_s"], 1)
        self.assertEqual(j.get("deadline"), deadline)
        self.assertEqual(j.get("freeze_by"), advanced)
        self.assertIsNone(j.get("commitment"))
        self.assertEqual(j.rows("SELECT * FROM inference"), [])
