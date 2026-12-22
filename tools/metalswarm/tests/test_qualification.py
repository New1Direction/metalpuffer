"""Qualification can move on only before the holdout and never retries a failed release."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.metalswarm.common import Blocked, Invalid, read
from tools.metalswarm.engine import fallback, freeze
from tools.metalswarm.recipes import PACKED
from tools.metalswarm.store import Journal
from tools.metalswarm.trials import one, queue_ablation
from tools.metalswarm.workspace import check_release


class QualificationFailures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.j = Journal(self.root, create=True)
        self.addCleanup(self.j.close)
        self.j.register()

    def select(self):
        origin = dict(
            id=1,
            owner="cpu-01",
            reviewer="review-01",
            area="cpu",
            risk="episode drift",
            falsifier="mismatched logs",
            expected=1,
        )
        change = queue_ablation(self.j, origin, "test", PACKED)
        eid = change["id"]
        self.j.db.execute("UPDATE experiments SET state='accepted',review='{}' WHERE id=?", (eid,))
        self.j.set("chosen", eid)
        return eid

    def test_bad_release_is_a_recorded_failure_not_a_busy_machine(self):
        folder = self.root / "release"
        with (
            patch("tools.metalswarm.workspace.BUILDER", self.root / "builder.lock"),
            patch("tools.metalswarm.workspace.run", side_effect=Invalid("parity gate exited 1")) as run,
        ):
            with self.assertRaisesRegex(Invalid, "parity gate"):
                check_release(self.root, folder)
            self.assertEqual(run.call_count, 1)
        (attempt,) = read(folder / "outcomes.json")
        self.assertFalse(attempt["passed"])
        self.assertEqual(attempt["error"], "parity gate exited 1")

    def test_transient_resource_block_does_not_change_selection(self):
        eid = self.select()
        with (
            patch("tools.metalswarm.engine.verify_manifest"),
            patch("tools.metalswarm.engine.building", side_effect=Blocked("busy lock")),
        ):
            with self.assertRaisesRegex(Blocked, "busy lock"):
                freeze(self.j, {}, None)
        self.assertEqual(self.j.get("chosen"), eid)
        self.assertEqual(one(self.j, eid)["state"], "accepted")
        self.assertIsNone(self.j.get("rejection:" + str(eid)))

    def test_early_failure_rejects_one_candidate_and_leaves_holdout_unseen(self):
        eid = self.select()
        with (
            patch("tools.metalswarm.engine.verify_manifest"),
            patch("tools.metalswarm.engine.building", side_effect=Invalid("release failed")),
        ):
            freeze(self.j, {}, None)
        self.assertEqual(one(self.j, eid)["state"], "disqualified")
        self.assertEqual(self.j.get("rejection:" + str(eid))["error"], "release failed")
        self.assertIsNone(self.j.get("chosen"))
        self.assertIsNone(self.j.get("freeze"))
        self.assertFalse(self.j.rows("SELECT * FROM launches"))

    def test_cannot_select_again_after_launch_scheduling(self):
        eid = self.select()
        self.j.plan("final", [dict(seed=19, arm="candidate", revision="test")])
        with (
            patch("tools.metalswarm.engine.verify_manifest"),
            patch("tools.metalswarm.engine.building", side_effect=Invalid("gate")),
        ):
            with self.assertRaisesRegex(Invalid, "cannot change a frozen finalist"):
                freeze(self.j, {}, None)
        self.assertEqual(one(self.j, eid)["state"], "accepted")
        self.assertEqual(self.j.get("chosen"), eid)
        self.assertEqual(self.j.results("final")[0]["state"], "planned")

    def test_failed_last_control_cannot_be_run_again(self):
        control = fallback(self.j)
        with (
            patch("tools.metalswarm.engine.verify_manifest"),
            patch("tools.metalswarm.engine.building", side_effect=Invalid("failed control")) as build,
        ):
            for _ in range(2):
                with self.assertRaisesRegex(Blocked, "remains sealed"):
                    freeze(self.j, {}, None)
            self.assertEqual(build.call_count, 1)
        self.assertEqual(self.j.get("failed_control_release")["experiment"], control["id"])
        self.assertFalse(self.j.rows("SELECT * FROM launches"))
        self.assertIsNone(self.j.get("freeze"))
