import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from tools.metalswarm.clockwork import coverage, phase, readiness, start_clock
from tools.metalswarm.common import DAY, Blocked, Invalid, atomic, lock, read, seal
from tools.metalswarm.faults import crash_drill, verify_recovery
from tools.metalswarm.monitor import problems
from tools.metalswarm.roles import PILOT, PROTECTED, ROLES
from tools.metalswarm.store import Journal
from tools.metalswarm.trials import order_for


class JournalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.j = Journal(self.root, create=True)
        self.addCleanup(self.j.close)

    def test_roster_is_not_activity(self):
        self.assertEqual(len(ROLES), 32)
        self.assertEqual(len(PROTECTED), 4)
        self.assertEqual(
            [
                sum(f == family for f, _ in ROLES.values())
                for family in ("cpu", "metal", "ppo", "sample", "startup", "review", "coord")
            ],
            [8, 6, 5, 4, 3, 4, 2],
        )
        self.j.register()
        self.assertEqual(readiness(self.j, True)["credited"], 0)
        self.assertEqual(set(readiness(self.j, True)["missing"]), set(PILOT))
        with self.assertRaises(Invalid):
            self.j.register(pilot=False)
        with self.assertRaises(Invalid):
            start_clock(self.j)
        self.assertIsNone(self.j.get("start"))

    def test_schedule_is_private_and_fixed(self):
        j = self.j
        j.seal_schedule()
        marker = j.get("commitment")
        self.assertEqual(len(marker), 64)
        self.assertFalse((self.root / "sealed/final.json").stat().st_mode & 0o222)
        j.seal_schedule()
        self.assertEqual(marker, j.get("commitment"))
        with self.assertRaises(Invalid):
            j.unseal()
        job = order_for(j, "dev", 10)
        self.assertEqual(job, order_for(j, "dev", 10))
        self.assertEqual(sum(r["first"] == "candidate" for r in job), 5)
        self.assertTrue(all(r["seed"] < 1100000000 for r in job))
        with self.assertRaises(Invalid):
            order_for(j, "dev", 8)
        with self.assertRaises(sqlite3.IntegrityError):
            j.set("commitment", "fake")
        j.set("freeze", dict(label="test-only"))
        j.set("deadline", time.time() + 10)
        order = j.unseal()
        self.assertEqual(len({r["seed"] for r in order}), 100)
        for i in range(0, 100, 10):
            self.assertEqual(sum(p["first"] == "baseline" for p in order[i : i + 10]), 5)
        atomic(self.root / "sealed/final.json", {}, mode=0o400)
        with self.assertRaises(Invalid):
            j.unseal()

    def test_log_immutable_and_transactional(self):
        self.j.log("start", {"test": True})
        anchor = self.j.chain()
        with self.assertRaises(RuntimeError):
            with self.j.tx():
                self.j.event("drill", "fail", {})
                raise RuntimeError
        self.assertEqual(anchor, self.j.chain())
        for stmt in ("DELETE FROM events", "UPDATE events SET actor='new'", "DELETE FROM meta"):
            with self.assertRaises(sqlite3.IntegrityError):
                self.j.db.execute(stmt)

    def test_finished_trials_never_replaced(self):
        spec = [dict(arm=arm, seed=5, revision="fixture") for arm in ("baseline", "candidate")]
        j = self.j
        j.plan("pair", spec)
        j.plan("pair", spec)
        with self.assertRaises(Invalid):
            j.plan("pair", spec[::-1])
        with self.assertRaises(Invalid):
            j.begin(2)
        j.begin(1)
        with self.assertRaises(Invalid):
            j.begin(2)
        j.finish(1, error="deliberate")
        with self.assertRaises(Invalid):
            j.begin(1)
        with self.assertRaises(Invalid):
            j.finish(1, evidence={"score": 800})
        j.begin(2)
        j.recover()
        self.assertEqual([r["state"] for r in j.results("pair")], ["failed", "failed"])
        with self.assertRaises(sqlite3.IntegrityError):
            j.db.execute("DELETE FROM launches")

    def test_expired_lease(self):
        self.j.enqueue("alpha", "test", "review", {})
        first = self.j.claim(ttl=-1)
        second = self.j.claim()
        self.assertNotEqual(first["lease"], second["lease"])
        with self.assertRaises(Invalid):
            self.j.settle(first["lease"], {})
        self.j.renew(second["lease"])
        self.j.settle(second["lease"], {})
        self.assertIsNone(self.j.claim())

    def test_scheduling_and_stop(self):
        j = self.j
        j.enqueue("b", "test", "trial", {}, 1)
        j.enqueue("a", "test", "trial", {}, 2)
        self.assertEqual(j.claim()["name"], "a")
        j.request("pause")
        self.assertIsNone(j.claim())
        j.request("resume")
        self.assertEqual(j.claim()["name"], "b")
        j.request("stop")
        with self.assertRaises(Invalid):
            j.request("resume")

    def test_real_child_crashes(self):
        result = crash_drill(self.root)
        verify_recovery(self.root / "fault-journal", result)
        with self.assertRaises(Invalid):
            verify_recovery(self.root / "fault-journal", result | dict(recovered_jobs=2))
        self.assertEqual(result["worker_signal"], "SIGKILL")
        self.assertEqual(result["launch_state"], "failed")
        self.assertTrue(result["deadline_unchanged"])

    def test_clocks_and_gaps(self):
        j = self.j
        j.set("start", 1000.0)
        j.set("deadline", 1000.0 + DAY)
        j.set("freeze_by", 1000.0 + 20 * 3600)
        self.assertEqual(phase(j, 1001), "controls")
        self.assertEqual(phase(j, 1000.0 + 3 * 3600), "search")
        self.assertEqual(phase(j, 1000.0 + 17 * 3600), "integration")
        self.assertEqual(phase(j, 1000.0 + 20 * 3600), "freeze")
        self.assertEqual(phase(j, 1000.0 + DAY), "deadline")
        j.gap(1100.0, 1200.0, "downtime")
        j.gap(1150.0, 1250.0, "overlap")
        self.assertEqual(coverage(j, 1300)["downtime"], 150)
        self.assertEqual(coverage(j, 1300)["observed"], 150)
        with self.assertRaises(sqlite3.IntegrityError):
            j.set("deadline", 2000)

    def test_machine_exclusion_and_no_overwrite(self):
        with lock(self.root / "lock"):
            with self.assertRaises(Blocked):
                with lock(self.root / "lock"):
                    pass
        seal(self.root / "record", {"ok": True})
        with self.assertRaises(FileExistsError):
            seal(self.root / "record", {})
        self.assertTrue(read(self.root / "record")["ok"])

    def test_unavailable_idle_sensors_fail_closed(self):
        quiet = dict(
            thermal="nominal",
            disk_gb=7,
            pressure="normal",
            available_mb=4096,
            cpu=5,
            gpu=5,
            gpu_before=5,
            swapout_delta=0,
        )
        self.assertFalse(problems(quiet, timing=True))
        for change in (
            dict(thermal="critical"),
            dict(disk_gb=1),
            dict(available_mb=500),
            dict(gpu=None),
            dict(cpu=None),
            dict(swapout_delta=3),
            dict(gpu=40),
            dict(pressure="warning"),
        ):
            self.assertTrue(problems(quiet | change, timing=True))
