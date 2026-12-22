import tempfile
import unittest
from pathlib import Path

from tools.metalswarm import designs
from tools.metalswarm.clockwork import readiness
from tools.metalswarm.common import Invalid
from tools.metalswarm.engine import next_action
from tools.metalswarm.store import Journal


class DesignTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.j = Journal(Path(td.name).resolve(), create=True)
        self.addCleanup(self.j.close)
        self.j.register()
        self.detail = {"research": "Reuse the recurrent tile across adjacent passes"}
        with self.j.tx():
            self.number = self.j.remember("cpu-01", "design awaiting review", self.detail)
            designs.submit(self.j, "cpu-01", self.number, self.detail, 123)

    def test_assigned_independent_review_survives_restart(self):
        j = self.j
        first = next_action(j, "search")
        self.assertEqual(first["agent"], "coord-01")
        self.assertEqual(first["action"], "design_review")
        self.assertEqual(first["design_id"], self.number)
        with Journal(j.root, readonly=True) as other:
            self.assertEqual(first, other.get("active_task"))
        with self.assertRaisesRegex(Invalid, "peer"), j.tx():
            designs.transition(j, self.number, "cpu-01", "recommended")
        with j.tx():
            designs.transition(
                j,
                self.number,
                "coord-01",
                "recommended",
                review=dict(
                    decision="build",
                    test="Test two adjacent groups",
                    reason="Independent comparison is possible",
                ),
            )
            j.set("active_task", None)
        followup = next_action(j, "search")
        self.assertEqual(followup["action"], "formalize")
        self.assertEqual(followup["agent"], "cpu-01")
        with self.assertRaisesRegex(Invalid, "missing executable"), j.tx():
            designs.transition(j, self.number, "cpu-01", "proposed", experiment=1)
        with j.tx():
            designs.transition(
                j, self.number, "cpu-01", "unrealized", reason="No safe equivalent operation"
            )
        self.assertIsNone(designs.task(j))
        self.assertEqual(designs.fetch(j, self.number)["state"], "unrealized")
        self.assertEqual(readiness(j, True)["credited"], 0)
        self.assertEqual(j.rows("SELECT * FROM experiments"), [])

    def test_duplicate_and_rejected_entries_never_become_experiments(self):
        j = self.j
        duplicate = self.detail["research"].upper() + "!"
        self.assertEqual(j.get(designs.fingerprint(duplicate)), self.number)
        with self.assertRaisesRegex(Invalid, "repeated design"), j.tx():
            designs.submit(j, "startup-03", 9, dict(research=duplicate), 124)
        with j.tx():
            designs.transition(
                j,
                self.number,
                "coord-01",
                "rejected",
                review=dict(
                    decision="reject", reason="State alias across adjacent tiles", test="Check hidden state"
                ),
            )
        self.assertEqual(len(designs.all_designs(j)), 1)
        with self.assertRaises(Invalid), j.tx():
            designs.transition(j, self.number, "cpu-01", "proposed", experiment=1)
        self.assertFalse(designs.task(j))
        self.assertFalse(j.rows("SELECT * FROM launches"))
